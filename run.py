"""MLFFNet detection train/evaluate/predict entry points; --help imports no model."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--config", default="gpu_config.json")
    training.add_argument("--resume")
    training.add_argument("--initialize-from")
    training.add_argument("--backbone-weights")
    training.add_argument("--epochs", type=int)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--output")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--annotations")
    evaluation.add_argument("--images")
    evaluation.add_argument("--output", default="artifacts/evaluation.json")
    prediction = sub.add_parser("predict")
    prediction.add_argument("--image", required=True)
    prediction.add_argument("--output", default="artifacts/prediction")
    for command in (evaluation, prediction):
        command.add_argument("--checkpoint", required=True)
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    args = parser.parse_args()
    from mlffnet.engine import train, read_checkpoint, make_model, evaluate
    from gpu_runtime import require_device, Precision
    if args.command == "train":
        print(train(args.config, args.device, args.resume, args.initialize_from, args.backbone_weights,
                    args.precision, args.epochs, args.batch_size, args.output))
        return
    saved = read_checkpoint(args.checkpoint)
    device = require_device(args.device)
    model = make_model(saved, device)
    precision = Precision(device, args.precision or saved["precision"])
    data = saved["config"]["data"]
    if args.command == "evaluate":
        from mlffnet.data import load_coco, assert_disjoint
        if bool(args.annotations) != bool(args.images):
            parser.error("Supply both --annotations and --images for an evaluation override")
        entry = {"annotations": str(Path(args.annotations).resolve()), "images": str(Path(args.images).resolve())} if args.annotations else data.get("val")
        if not entry:
            parser.error("This profile has no val split; explicitly supply evaluation --annotations and --images")
        rows, _ = load_coco(entry["annotations"], entry["images"], data["class_names"])
        assert_disjoint(saved["split_entries"][0], rows)
        settings = saved["config"]["validation"]
        result = evaluate(model, entry, data, precision, settings["batch_size"], settings["confidence"], settings["iou"])
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
    else:
        from mlffnet.data import read_image
        from mlffnet.inference import infer, save_prediction
        image = read_image(args.image, data["preprocessing"])
        result = infer(model, [image], precision)[0]
        save_prediction(image, result, args.output, data["class_names"],
                        {"image": str(Path(args.image).resolve()), "checkpoint": str(Path(args.checkpoint).resolve()),
                         "preprocessing": data["preprocessing"], "display_overlay_confidence": .5,
                         "model_score_floor": model.config.score_threshold})
        print(Path(args.output).resolve())


if __name__ == "__main__":
    main()
