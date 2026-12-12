"""Single-device epoch training, held-out COCO evaluation and safe checkpoints."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpu_runtime import Precision, require_device
from .data import DetectionDataset, assert_disjoint, collate, load_coco
from .detector import MLFFNet
from .inference import infer


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    names = config["data"]["class_names"]
    if len(names) != config["model"]["num_classes"] or len(set(names)) != len(names):
        raise ValueError("Configured foreground class names/counts disagree")
    for key in ("train", "val", "test"):
        entry = config["data"].get(key)
        if entry:
            for field in ("annotations", "images"):
                entry[field] = str((path.parent / entry[field]).resolve())
    config["training"]["output"] = str((path.parent / config["training"]["output"]).resolve())
    return config


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def equal_config(first, second):
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(generator):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, generator, device):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if device.type == "cuda":
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same visible CUDA device count")
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(state, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def make_model(saved, device):
    if saved.get("format") != "mlffnet_detection_v1":
        raise ValueError("Expected an MLFFNet detection checkpoint")
    model = MLFFNet(saved["model_config"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model


def initialize_backbone(model, path):
    saved = read_checkpoint(path)
    fields = ("widths", "pyramid_channels", "ms_kernels", "ncam_kernel")
    previous = saved.get("model_config", {})
    current = asdict(model.config)
    if saved.get("format") != "mlffnet_pretrain_v1" or "backbone" not in saved or not equal_config(
        {key: previous.get(key) for key in fields}, {key: current[key] for key in fields}
    ):
        raise ValueError("Use a matching custom MLFFNet feature pretraining checkpoint")
    model.backbone.load_state_dict(saved["backbone"], strict=True)


def make_dataset(entry, data, training=False):
    return DetectionDataset(entry["annotations"], entry["images"], data["class_names"],
                            data["preprocessing"], training, data.get("augmentation"))


def evaluate(model, entry, data, precision, batch_size=1, confidence=.5, iou=.5):
    from .metrics import evaluate_detections
    dataset = make_dataset(entry, data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    predictions = {}
    for images, targets in loader:
        outputs = infer(model, images, precision)
        for target, output in zip(targets, outputs):
            predictions[int(target["image_id"].item())] = {key: output[key].tolist() for key in ("boxes", "scores", "labels")}
    result = evaluate_detections(dataset.rows, predictions, data["class_names"], confidence, iou)
    result["annotation_file"] = entry["annotations"]
    result["preprocessing"] = data["preprocessing"]
    result["model_score_floor"] = model.config.score_threshold
    result["detections_per_image"] = model.config.detections_per_image
    return result


def train(config_path, device_name="cuda:0", resume=None, initialize_from=None, backbone_weights=None,
          precision_override=None, epochs=None, batch_size=None, output_override=None):
    if sum(bool(x) for x in (resume, initialize_from, backbone_weights)) > 1:
        raise ValueError("Choose one of --resume, --initialize-from or --backbone-weights")
    config = load_config(config_path)
    data, options = config["data"], config["training"]
    if epochs is not None:
        options["epochs"] = epochs
    if batch_size is not None:
        options["batch_size"] = batch_size
    if precision_override:
        options["precision"] = precision_override
    if min(options["epochs"], options["batch_size"], options["decay_every"], options["validation_every"]) < 1 or options["workers"] < 0:
        raise ValueError("Invalid epoch/batch/decay/validation/worker settings")
    if options["lr"] <= 0 or options["weight_decay"] < 0 or not 0 < options["decay_gamma"] <= 1:
        raise ValueError("Invalid optimizer/schedule settings")
    if options["phase"] not in ("heads", "finetune"):
        raise ValueError("Training phase must be heads or finetune")
    if options["phase"] == "heads" and not (resume or initialize_from or backbone_weights):
        raise ValueError("Head transfer requires a trained checkpoint; refusing a frozen random backbone")
    dataset = make_dataset(data["train"], data, True)
    splits = [dataset.rows]
    for key in ("val", "test"):
        if data.get(key):
            entry = data[key]
            rows, _ = load_coco(entry["annotations"], entry["images"], data["class_names"])
            splits.append(rows)
            if key == "val" and not any(row["objects"] for row in rows):
                raise ValueError("Validation needs at least one annotated object for AP checkpoint selection")
    assert_disjoint(*splits)
    if options["select_best"] and not data.get("val"):
        raise ValueError("Validation checkpoint selection requires a separate val split")
    output = Path(output_override or options["output"]).resolve()
    if (output/"last.pt").exists() and not resume:
        raise FileExistsError("Use --resume or a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    options["output"] = str(output)
    device = require_device(device_name)
    seed_all(options["seed"])
    generator = torch.Generator().manual_seed(options["seed"])
    model = MLFFNet(config["model"]).to(device)
    if backbone_weights:
        initialize_backbone(model, backbone_weights)
    if initialize_from:
        saved = read_checkpoint(initialize_from)
        if saved.get("format") != "mlffnet_detection_v1" or not equal_config(saved["model_config"], asdict(model.config)):
            raise ValueError("Initialization architecture changed")
        if saved["config"]["data"]["class_names"] != data["class_names"]:
            raise ValueError("Initialization class ordering changed")
        for key in ("val", "test"):
            if data.get(key):
                entry = data[key]
                held_out, _ = load_coco(entry["annotations"], entry["images"], data["class_names"])
                assert_disjoint(saved["split_entries"][0], held_out)
        model.load_state_dict(saved["model"], strict=True)
    model.freeze_backbone = options["phase"] == "heads"
    if model.freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=options["lr"], betas=(.9, .999),
                                 weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=options["decay_every"], gamma=options["decay_gamma"])
    precision = Precision(device, options["precision"])
    start, best = 0, -1.
    if resume:
        saved = read_checkpoint(resume)
        if saved.get("format") != "mlffnet_detection_v1" or not equal_config(saved["model_config"], asdict(model.config)):
            raise ValueError("Resume architecture changed")
        if saved["split_entries"] != splits or saved["config"]["data"] != data:
            raise ValueError("Resume data/split/preprocessing changed")
        if saved["config"]["validation"] != config["validation"]:
            raise ValueError("Resume validation settings changed")
        for key, value in options.items():
            if key != "output" and saved["config"]["training"].get(key) != value:
                raise ValueError("Resume training setting changed: " + key)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        precision.restore(saved)
        restore_rng(saved["rng"], generator, device)
        start, best = saved["epoch"] + 1, saved["best_validation_AP"]
    loader = DataLoader(dataset, batch_size=options["batch_size"], shuffle=True, num_workers=options["workers"],
                        collate_fn=collate, generator=generator, worker_init_fn=seed_worker,
                        pin_memory=device.type == "cuda", persistent_workers=False)
    (output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    validation = config["validation"]
    for epoch in range(start, options["epochs"]):
        model.train()
        begin, count, totals = time.monotonic(), 0, {}
        for images, targets in loader:
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                losses = model(images, targets)
                loss = sum(losses.values())
            precision.backward_step(loss, optimizer, parameters, options["clip_grad"])
            for key, value in {"loss": loss, **losses}.items():
                totals[key] = totals.get(key, 0.) + float(value.detach()) * len(images)
            count += len(images)
        result = None
        if data.get("val") and ((epoch + 1) % options["validation_every"] == 0 or epoch + 1 == options["epochs"]):
            result = evaluate(model, data["val"], data, precision, validation["batch_size"],
                              validation["confidence"], validation["iou"])
        improved = bool(result is not None and options["select_best"] and result["summary"]["AP"] > best)
        if improved:
            best = result["summary"]["AP"]
        used_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        state = {"format": "mlffnet_detection_v1", "model": model.state_dict(), "model_config": asdict(model.config),
                 "config": config, "split_entries": splits, "epoch": epoch, "best_validation_AP": best,
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "rng": rng_state(generator), **precision.state()}
        save_checkpoint(state, output/"last.pt")
        if improved:
            save_checkpoint(state, output/"best.pt")
        record = {"epoch": epoch + 1, "lr": used_lr, "train": {key: value/max(count, 1) for key, value in totals.items()},
                  "seconds": time.monotonic() - begin, "validation": result["summary"] if result else None}
        with (output/"history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
    return output
