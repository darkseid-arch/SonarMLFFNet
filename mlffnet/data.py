"""Strict COCO detection loading, scene separation and paired augmentation."""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.utils.data import Dataset


def load_coco(annotation_file, image_root, class_names):
    annotation_file, image_root = Path(annotation_file).resolve(), Path(image_root).resolve()
    data = json.loads(annotation_file.read_text(encoding="utf-8-sig"))
    categories = data.get("categories", [])
    category_by_name = {item["name"]: item["id"] for item in categories}
    if len(category_by_name) != len(categories) or len({item["id"] for item in categories}) != len(categories):
        raise ValueError("Duplicate category IDs/names")
    if len(class_names) != len(set(class_names)) or set(category_by_name) != set(class_names):
        raise ValueError(f"COCO category names must match configured class_names exactly: {sorted(category_by_name)}")
    mapping = {category_by_name[name]: i + 1 for i, name in enumerate(class_names)}
    images, filenames, rows = {}, set(), []
    for item in data.get("images", []):
        identifier = item["id"]
        if not isinstance(identifier, int) or identifier in images:
            raise ValueError("Image IDs must be unique integers")
        filename = item["file_name"]
        path = (image_root / filename).resolve()
        if not path.is_relative_to(image_root) or path in filenames:
            raise ValueError("Image paths must be unique and contained in image_root")
        if not path.is_file() or min(int(item["width"]), int(item["height"])) < 2:
            raise ValueError(f"Missing image or invalid declared dimensions: {path}")
        group_value = item.get("group_id")
        if group_value is None:
            group_value = item.get("scene_id")
        group = str(group_value) if group_value is not None else Path(filename).stem
        if not group:
            raise ValueError("Source scene/group cannot be empty")
        row = {"id": identifier, "image": str(path), "width": int(item["width"]),
               "height": int(item["height"]), "group": group, "objects": []}
        images[identifier] = row
        filenames.add(path)
        rows.append(row)
    if not rows:
        raise ValueError("COCO image list is empty")
    seen = set()
    for item in data.get("annotations", []):
        identifier = item["id"]
        if identifier in seen or item["image_id"] not in images or item["category_id"] not in mapping:
            raise ValueError("Duplicate annotation or unknown image/category")
        seen.add(identifier)
        if item.get("iscrowd", 0) or item.get("ignore", 0):
            raise ValueError("Crowd/ignore objects need an explicit protocol; this release requires fully annotated non-crowd boxes")
        row = images[item["image_id"]]
        x, y, width, height = map(float, item["bbox"])
        if not np.isfinite((x, y, width, height)).all() or min(x, y) < 0 or min(width, height) <= 0:
            raise ValueError(f"Invalid xywh box in annotation {identifier}")
        if x + width > row["width"] + 1e-4 or y + height > row["height"] + 1e-4:
            raise ValueError(f"Box extends outside image in annotation {identifier}")
        row["objects"].append({"box": [x, y, min(x + width, row["width"]), min(y + height, row["height"])],
                               "label": mapping[item["category_id"]], "annotation_id": identifier})
    return rows, mapping


def assert_disjoint(*splits):
    for i, first in enumerate(splits):
        for second in splits[i + 1:]:
            for field in ("image", "group"):
                overlap = {row[field] for row in first} & {row[field] for row in second}
                if overlap:
                    raise ValueError(f"Split leakage in {field}: {sorted(overlap)[:5]}")


def read_image(path, preprocessing):
    with Image.open(path) as image:
        if image.mode not in ("RGB", "L", "RGBA", "P"):
            raise ValueError("Use documented 8-bit grayscale/RGB images; explicitly convert other sensor ranges first")
        image = image.convert("RGB")
        radius = float(preprocessing.get("gaussian_radius", 0))
        if radius < 0:
            raise ValueError("Gaussian radius must be nonnegative")
        if radius:
            image = image.filter(ImageFilter.GaussianBlur(radius))
        if preprocessing.get("equalize", False):
            image = ImageOps.equalize(image)
        array = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255


class DetectionDataset(Dataset):
    def __init__(self, annotations, image_root, class_names, preprocessing, training=False, augmentation=None):
        self.rows, self.category_mapping = load_coco(annotations, image_root, class_names)
        self.preprocessing, self.training = preprocessing, training
        self.augmentation = augmentation or {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(row["image"], self.preprocessing)
        h, w = image.shape[-2:]
        if (w, h) != (row["width"], row["height"]):
            raise ValueError(f"Decoded image size differs from COCO metadata: {row['image']}")
        boxes = torch.tensor([item["box"] for item in row["objects"]], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([item["label"] for item in row["objects"]], dtype=torch.int64)
        if self.training:
            if random.random() < self.augmentation.get("horizontal_flip", 0):
                image = image.flip(-1)
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            if random.random() < self.augmentation.get("vertical_flip", 0):
                image = image.flip(-2)
                boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
            if random.random() < self.augmentation.get("channel_shuffle", 0):
                channels = list(range(3))
                random.shuffle(channels)
                image = image[channels]
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([row["id"]], dtype=torch.int64),
                  "area": (boxes[:, 2:] - boxes[:, :2]).prod(1), "iscrowd": torch.zeros(len(boxes), dtype=torch.int64)}
        return image, target


def collate(batch):
    return tuple(map(list, zip(*batch)))
