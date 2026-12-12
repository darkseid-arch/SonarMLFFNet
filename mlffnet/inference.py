"""Prediction export with an explicit zero-based external foreground schema."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch


@torch.inference_mode()
def infer(model, images, precision):
    model.eval()
    device = next(model.parameters()).device
    with precision.autocast():
        outputs = model([image.to(device) for image in images])
    result = []
    for output in outputs:
        converted = {key: value.detach().cpu() for key, value in output.items()}
        if not torch.isfinite(converted["boxes"]).all() or not torch.isfinite(converted["scores"]).all():
            raise FloatingPointError("Nonfinite prediction; inspect weights or use FP32")
        result.append(converted)
    return result


def save_prediction(image, output, directory, class_names, metadata=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rgb = Image.fromarray(np.rint(image.permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8))
    rgb.save(directory/"input.png")
    height, width = image.shape[-2:]
    # Internal 0 is background. External foreground IDs are 0..K-1.
    payload = {"width": width, "height": height, "boxes": output["boxes"].tolist(),
               "scores": output["scores"].tolist(), "labels": (output["labels"] - 1).tolist(),
               "class_names": list(class_names), "metadata": metadata or {}}
    (directory/"detections.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay)
    for box, score, label in zip(payload["boxes"], payload["scores"], payload["labels"]):
        if score < .5:
            continue
        draw.rectangle(box, outline=(90, 235, 190), width=max(1, width // 250))
        draw.text((box[0] + 2, max(0, box[1] - 12)), f"{class_names[label]} {score:.2f}", fill=(90, 235, 190))
    overlay.save(directory/"overlay.png")
    return payload
