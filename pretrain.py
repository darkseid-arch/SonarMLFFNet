"""Optional ImageFolder classification pretraining for the custom feature extractor.

No dataset or pretrained weights are downloaded automatically.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default="configs/dl_full.json")
    parser.add_argument("--train", required=True, help="ImageFolder training root: root/class_name/images")
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--decay-every", type=int, default=1000)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="artifacts/pretrain")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.decay_every) < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("Use positive epochs/batch/decay/lr and nonnegative workers")
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from torchvision.transforms import Compose, RandomResizedCrop, RandomHorizontalFlip, ToTensor
    from gpu_runtime import require_device, Precision
    from mlffnet.detector import ModelConfig
    from mlffnet.modules import FeatureBackbone
    from mlffnet.engine import seed_all, seed_worker, rng_state, restore_rng, read_checkpoint, save_checkpoint, equal_config
    from dataclasses import asdict

    config = ModelConfig(**json.loads(Path(args.config).read_text(encoding="utf-8"))["model"])
    config.validate()
    device = require_device(args.device)
    seed_all(42)
    generator = torch.Generator().manual_seed(42)
    dataset = ImageFolder(args.train, transform=Compose([RandomResizedCrop(224), RandomHorizontalFlip(), ToTensor()]))
    if len(dataset.classes) < 2:
        raise ValueError("Classification pretraining needs at least two real classes")
    signature = hashlib.sha256(json.dumps(dataset.samples).encode()).hexdigest()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=generator, worker_init_fn=seed_worker, persistent_workers=False,
                        pin_memory=device.type == "cuda")

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = FeatureBackbone(config)
            self.head = nn.Linear(5 * config.pyramid_channels, len(dataset.classes))

        def forward(self, images):
            levels = self.backbone(images)
            return self.head(torch.cat([feature.mean((-2, -1)) for feature in levels.values()], 1))

    model = Classifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .999), weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_every, gamma=.1)
    precision = Precision(device, args.precision)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/"last.pt").exists() and not args.resume:
        raise FileExistsError("Use --resume or another output directory")
    options = vars(args).copy()
    options["train"] = str(Path(args.train).resolve())
    start = 0
    if args.resume:
        saved = read_checkpoint(args.resume)
        if saved.get("format") != "mlffnet_pretrain_v1" or not equal_config(saved["model_config"], asdict(config)):
            raise ValueError("Pretraining architecture changed")
        if saved["class_to_idx"] != dataset.class_to_idx or saved["sample_signature"] != signature:
            raise ValueError("Pretraining classes/sample paths changed")
        for key, value in options.items():
            if key not in ("resume", "output") and saved["options"].get(key) != value:
                raise ValueError("Pretraining option changed: " + key)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        precision.restore(saved)
        restore_rng(saved["rng"], generator, device)
        start = saved["epoch"] + 1
    for epoch in range(start, args.epochs):
        model.train()
        total, count, correct = 0., 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                logits = model(images)
                loss = nn.functional.cross_entropy(logits.float(), labels)
            precision.backward_step(loss, optimizer, model.parameters(), 1.)
            total += float(loss.detach()) * len(images)
            count += len(images)
            correct += int((logits.argmax(1) == labels).sum())
        used_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        state = {"format": "mlffnet_pretrain_v1", "model_config": asdict(config), "model": model.state_dict(),
                 "backbone": model.backbone.state_dict(), "epoch": epoch, "options": options,
                 "class_to_idx": dataset.class_to_idx, "sample_signature": signature,
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "rng": rng_state(generator), **precision.state()}
        save_checkpoint(state, output/"last.pt")
        record = {"epoch": epoch + 1, "loss": total/count, "train_accuracy": correct/count, "lr": used_lr}
        with (output/"history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
    print(output)


if __name__ == "__main__":
    main()
