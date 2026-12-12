"""Standard-library static verification only. Does not import any model package."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import struct
from urllib.parse import unquote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="SOURCE_CHECKS.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sources = sorted(root.rglob("*.py"))
    trees = {path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path)) for path in sources}
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                directory = path.parent
                for _ in range(node.level - 1):
                    directory = directory.parent
                target = directory.joinpath(*(node.module or "").split("."))
            elif node.module and (node.module.startswith("mlffnet") or node.module == "gpu_runtime"):
                target = root.joinpath(*node.module.split("."))
            else:
                continue
            assert target.with_suffix(".py").is_file() or (target/"__init__.py").is_file(), (path, node.lineno)
    model_tree = trees[root/"mlffnet/detector.py"]
    fields = {n.target.id for cls in model_tree.body if isinstance(cls, ast.ClassDef) and cls.name == "ModelConfig"
              for n in cls.body if isinstance(n, ast.AnnAssign)}
    configs = [root/"gpu_config.json", *sorted((root/"configs").glob("*.json"))]
    assert len(configs) == 7
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        model, data, training = [config[key] for key in ("model", "data", "training")]
        assert not set(model) - fields
        assert model["num_classes"] == len(data["class_names"]) >= 1
        assert len(set(data["class_names"])) == len(data["class_names"])
        assert len(model["widths"]) == len(model["anchor_sizes"]) == 5
        assert all(width >= 16 and width % (2 * len(model["ms_kernels"])) == 0 for width in model["widths"])
        assert tuple(model["ms_kernels"]) == (3, 5, 7, 9)
        assert tuple(model["anchor_sizes"]) == (32, 64, 128, 256, 256)
        assert tuple(model["anchor_ratios"]) == (.5, 1., 2.)
        assert model["roi_dimension"] % model["relation_heads"] == 0
        assert model["min_size"] >= 64 and max(model["train_sizes"]) <= model["max_size"]
        assert bool(data["val"]) == training["select_best"]
        assert min(training["epochs"], training["batch_size"], training["decay_every"], training["validation_every"]) > 0
        assert training["workers"] >= 0 and training["lr"] > 0
        assert training["precision"] in ("fp32", "fp16", "bf16") and training["phase"] in ("heads", "finetune")
        assert data["preprocessing"]["gaussian_radius"] >= 0
        assert all(0 <= value <= 1 for value in data["augmentation"].values())
        for key in ("train", "val", "test"):
            if data.get(key):
                assert set(data[key]) == {"annotations", "images"}
                assert all(not Path(value).is_absolute() for value in data[key].values())
        if path.stem.endswith("_full"):
            assert data["val"] is None and training["epochs"] == 10000 and training["batch_size"] == 32
            assert training["decay_every"] == 3000
    links = 0
    for path in root.rglob("*.md"):
        for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            href = match[1].strip("<>")
            if "://" in href or href.startswith("#"):
                continue
            assert (path.parent/unquote(href.split("#")[0])).exists(), (path, href)
            links += 1
    launcher = json.loads((root/"gpu_profile.json").read_text(encoding="utf-8"))
    for command in launcher["commands"].values():
        assert (root/command[0]).is_file()
    html = (root/"demo.html").read_text(encoding="utf-8")
    marker = re.search(r'<script id="demo-data" type="application/json">(.*?)</script>', html, re.S)
    assert marker is not None
    payload = json.loads(marker[1])
    assert payload == json.loads((root/"assets/demo_payload.json").read_text(encoding="utf-8"))
    provenance = json.loads((root/"assets/real_imagery/provenance.json").read_text(encoding="utf-8"))
    assert len(payload["samples"]) == len(provenance["samples"]) == 2
    for sample, record in zip(payload["samples"], provenance["samples"]):
        assert sample["id"] == record["id"] and sample["prediction"] is None
        raw = base64.b64decode(sample["image_url"].split(",", 1)[1], validate=True)
        assert raw == (root/record["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", raw[16:24]) == (record["width"], record["height"])
        assert record["prediction_available"] is False and record["raw_annotations_available"] is False
    assert "No model output loaded" in html and "burned" in html and "fetch(" not in html
    assert not re.search(r'<script[^>]+src=|<link[^>]+stylesheet', html)
    assert all(old not in html for old in ("SCFNet", "TerraSAR", "PROCEDURAL", "MFENet"))
    requirements = (root/"requirements.txt").read_text(encoding="utf-8")
    assert "torch==2.6.0" in requirements and "torchvision==0.21.0" in requirements and "pycocotools==2.0.8" in requirements
    assert (root/"third_party/torchvision_LICENSE").stat().st_size > 1000
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".md", ".json", ".html", ".txt", ".cff"):
            assert not re.search("[\u4e00-\u9fff\ufffd]", path.read_text(encoding="utf-8")), ("Non-English/replacement text", path)
    result = {"status": "passed", "mode": "static_only", "python_sources": len(sources),
              "training_profiles": len(configs), "local_markdown_links": links, "real_image_examples": 2,
              "default_model_predictions": 0,
              "checks": ["Python AST", "local imports", "config/model and class/anchor/head invariants",
                         "train/val selection protocols", "local links", "GPU entry targets",
                         "embedded PNG hashes/dimensions", "English text", "dependency pins/license notice"],
              "model_imported": False, "model_executed": False, "gpu_probed": False,
              "runtime_checks": "supplied_not_executed"}
    output = Path(args.output)
    output = output if output.is_absolute() else root/output
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
