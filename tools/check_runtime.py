"""Opt-in target-machine numerical checks. This script was NOT executed locally."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import torch
    from gpu_runtime import require_device, Precision
    from mlffnet.detector import MLFFNet, ModelConfig
    from mlffnet.modules import FeatureAssociation, relative_geometry
    from mlffnet.losses import binary_focal, multiclass_focal
    from mlffnet.inference import infer
    from mlffnet.data import assert_disjoint
    from mlffnet.metrics import evaluate_detections
    device = require_device(args.device)
    torch.manual_seed(42)
    config = ModelConfig(num_classes=2, widths=(16, 32, 32, 64, 64), pyramid_channels=8,
                         roi_dimension=32, relation_heads=4, relation_key_dimension=8, pool_size=3,
                         min_size=64, max_size=128, train_sizes=(64,), rpn_pre_nms=64,
                         rpn_train_proposals=16, rpn_test_proposals=16, roi_batch_size=16, rpn_batch_size=32)
    model = MLFFNet(config).to(device).train()
    images = [torch.rand(3, 85, 117, device=device), torch.rand(3, 79, 95, device=device)]
    targets = [{"boxes": torch.tensor([[15., 12., 60., 65.]], device=device),
                "labels": torch.tensor([1], dtype=torch.int64, device=device)},
               {"boxes": torch.empty(0, 4, device=device), "labels": torch.empty(0, dtype=torch.int64, device=device)}]
    losses = model(images, targets)
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    required = ("backbone.stages", "backbone.extract", "backbone.fuse", "backbone.attend", "backbone.pyramid",
                "rpn.head", "roi_heads.association", "roi_heads.box_predictor")
    for prefix in required:
        gradients = [p.grad for name, p in model.named_parameters() if name.startswith(prefix)]
        assert gradients and any(g is not None and g.abs().sum() > 0 for g in gradients), prefix
        assert all(g is None or torch.isfinite(g).all() for g in gradients), prefix
    extreme = torch.tensor([-100., 100.], device=device, requires_grad=True)
    stable = binary_focal(extreme, torch.tensor([1., 0.], device=device))
    stable += multiclass_focal(torch.stack((extreme, -extreme), 1), torch.tensor([1, 0], device=device))
    assert torch.isfinite(stable)
    stable.backward()
    boxes = torch.tensor([[2., 3., 12., 19.], [7., 9., 22., 31.]], device=device)
    torch.testing.assert_close(relative_geometry(boxes), relative_geometry(boxes * 3 + 15), atol=2e-5, rtol=2e-5)
    association = FeatureAssociation(32, 4, 8).to(device).eval()
    feature = torch.rand(2, 32, device=device)
    torch.testing.assert_close(association(feature, boxes), association(feature, boxes * 3 + 15), atol=2e-5, rtol=2e-5)
    assert association(feature[:0], boxes[:0]).shape == (0, 32)
    precision = Precision(device, "fp32")
    outputs = infer(model, images, precision)
    for image, output in zip(images, outputs):
        h, w = image.shape[-2:]
        b = output["boxes"]
        assert (b[:, :2] >= 0).all() and (b[:, 2] <= w + 1e-4).all() and (b[:, 3] <= h + 1e-4).all()
        assert (output["labels"] >= 1).all() and (output["labels"] <= 2).all()
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary)/"checkpoint.pt"
        torch.save({"model": model.state_dict(), "config": asdict(config)}, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restored = MLFFNet(saved["config"]).to(device).eval()
        restored.load_state_dict(saved["model"], strict=True)
        check = infer(restored, images, precision)
        for first, second in zip(outputs, check):
            for key in first:
                torch.testing.assert_close(first[key], second[key])
    rows = [{"id": 1, "width": 32, "height": 32, "objects": [{"box": [2., 3., 15., 18.], "label": 1}]},
            {"id": 2, "width": 32, "height": 32, "objects": []}]
    predictions = {1: {"boxes": [[2., 3., 15., 18.]], "scores": [.99], "labels": [1]},
                   2: {"boxes": [], "scores": [], "labels": []}}
    metric = evaluate_detections(rows, predictions, ["object"])
    assert abs(metric["summary"]["AP"] - 1) < 1e-6 and metric["fixed_threshold"]["F1"] == 1.
    empty = evaluate_detections(rows, {1: {"boxes": [], "scores": [], "labels": []}, 2: predictions[2]}, ["object"])
    assert empty["summary"]["AP"] == 0 and empty["fixed_threshold"]["FN"] == 1
    try:
        assert_disjoint([{"image": "/one.png", "group": "same"}], [{"image": "/two.png", "group": "same"}])
    except ValueError:
        pass
    else:
        raise AssertionError("Scene leakage was accepted")
    print("Target-machine numerical checks passed; no article score reproduction is implied.")


if __name__ == "__main__":
    main()
