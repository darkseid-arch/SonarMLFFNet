"""Convert Pascal VOC boxes to COCO or reserve validation groups from official training."""
import argparse
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def group_for(image, expression=None):
    if expression:
        match = re.search(expression, image)
        if not match or match.lastindex is None:
            raise ValueError(f"--group-regex needs a first capture matching {image}")
        return match.group(1)
    return Path(image).stem


def voc(args):
    from PIL import Image
    names = json.loads(Path(args.config).read_text(encoding="utf-8"))["data"]["class_names"]
    mapping = {name: i+1 for i, name in enumerate(names)}
    root = Path(args.images).resolve()
    records, annotations = [], []
    for image in sorted(root.glob(args.glob)):
        if not image.is_file() or image.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
            continue
        # Flat VOC XML directory; duplicate image stems are refused below.
        xml = Path(args.xml)/image.with_suffix(".xml").name
        if not xml.is_file() and not args.allow_unannotated_negatives:
            raise FileNotFoundError(f"Missing XML (not assumed negative): {xml}")
        with Image.open(image) as opened:
            width, height = opened.size
        identifier = len(records)+1
        records.append({"id": identifier, "file_name": image.relative_to(root).as_posix(), "width": width,
                        "height": height, "group_id": group_for(image.stem, args.group_regex)})
        if not xml.is_file():
            continue
        document = ET.parse(xml).getroot()
        size = document.find("size")
        if size is not None and (int(size.findtext("width")), int(size.findtext("height"))) != (width, height):
            raise ValueError(f"VOC size differs from actual image: {image}")
        for obj in document.findall("object"):
            name = obj.findtext("name")
            if name not in mapping:
                raise ValueError(f"Unknown VOC class {name!r}; edit configured class_names explicitly")
            if int(obj.findtext("difficult", "0")):
                raise ValueError("VOC difficult objects require an explicit evaluation/ignore policy")
            box = obj.find("bndbox")
            if box is None:
                raise ValueError("VOC object has no bndbox")
            x1, y1, x2, y2 = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            # VOC convention: 1-based inclusive. --zero-based permits already continuous annotations.
            if not args.zero_based:
                x1 -= 1
                y1 -= 1
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Invalid VOC coordinates in {xml}")
            annotations.append({"id": len(annotations)+1, "image_id": identifier, "category_id": mapping[name],
                                "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1), "iscrowd": 0})
    if not records or len({Path(row["file_name"]).stem for row in records}) != len(records):
        raise ValueError("No images or duplicate stems in flat VOC conversion")
    write_json(args.output, {"info": {"description": "Owner-provided VOC converted without image augmentation"},
                            "images": records, "annotations": annotations,
                            "categories": [{"id": i+1, "name": name} for i, name in enumerate(names)]})
    print(json.dumps({"images": len(records), "objects": len(annotations), "output": args.output}))


def holdout(args):
    if not 0 < args.val_fraction < 1:
        raise ValueError("Validation fraction must be in (0,1)")
    train = json.loads(Path(args.train).read_text(encoding="utf-8-sig"))
    test = json.loads(Path(args.test).read_text(encoding="utf-8-sig"))
    if sorted(train["categories"], key=lambda c: c["id"]) != sorted(test["categories"], key=lambda c: c["id"]):
        raise ValueError("Official train/test category schemas disagree")
    for document in (train, test):
        for image in document["images"]:
            existing = image.get("group_id")
            if existing is None:
                existing = image.get("scene_id")
            image["group_id"] = str(existing) if existing is not None else group_for(image["file_name"], args.group_regex)
            if not image["group_id"]:
                raise ValueError("Scene/group cannot be empty")
    groups = sorted({image["group_id"] for image in train["images"]})
    if len(groups) < 2:
        raise ValueError("At least two independent training groups are needed")
    if set(groups) & {image["group_id"] for image in test["images"]}:
        raise ValueError("Official training/test source groups overlap")
    random.Random(args.seed).shuffle(groups)
    count = min(len(groups)-1, max(1, round(len(groups)*args.val_fraction)))
    validation = set(groups[:count])
    destination = Path(args.output)
    for name in ("train.json", "val.json", "test.json", "split_protocol.json"):
        if (destination/name).exists():
            raise FileExistsError(destination/name)
    def subset(select_validation):
        images = [image for image in train["images"] if (image["group_id"] in validation) == select_validation]
        ids = {image["id"] for image in images}
        return {**train, "images": images, "annotations": [a for a in train["annotations"] if a["image_id"] in ids]}
    write_json(destination/"train.json", subset(False))
    write_json(destination/"val.json", subset(True))
    write_json(destination/"test.json", test)
    write_json(destination/"split_protocol.json", {"seed": args.seed, "validation_group_fraction": args.val_fraction,
                                                  "test_membership": "preserved", "source": "official training groups only"})
    print(destination.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("voc")
    convert.add_argument("--images", required=True)
    convert.add_argument("--xml", required=True)
    convert.add_argument("--config", default="gpu_config.json")
    convert.add_argument("--glob", default="*")
    convert.add_argument("--output", required=True)
    convert.add_argument("--zero-based", action="store_true")
    convert.add_argument("--allow-unannotated-negatives", action="store_true")
    split = commands.add_parser("holdout")
    split.add_argument("--train", required=True)
    split.add_argument("--test", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--val-fraction", type=float, default=.1)
    split.add_argument("--seed", type=int, default=42)
    for command in (convert, split):
        command.add_argument("--group-regex")
    args = parser.parse_args()
    (voc if args.command == "voc" else holdout)(args)


if __name__ == "__main__":
    main()
