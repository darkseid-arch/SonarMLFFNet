"""Official COCO bbox AP/AR and an explicitly thresholded detection P/R/F1."""
from contextlib import redirect_stdout
import io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def iou_one_to_many(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float64)
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(1)
    a = np.maximum(0, box[2:] - box[:2]).prod()
    b = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
    return intersection / np.maximum(a + b - intersection, 1e-12)


def fixed_threshold_counts(rows, predictions, confidence=.5, iou=.5):
    true_positive = false_positive = false_negative = 0
    for row in rows:
        prediction = predictions[row["id"]]
        truth = row["objects"]
        used = set()
        order = np.argsort(-np.asarray(prediction["scores"]), kind="stable")
        for index in order:
            if prediction["scores"][index] < confidence:
                continue
            candidates = [j for j, item in enumerate(truth)
                          if j not in used and item["label"] == prediction["labels"][index]]
            boxes = np.asarray([truth[j]["box"] for j in candidates], dtype=np.float64).reshape(-1, 4)
            overlaps = iou_one_to_many(np.asarray(prediction["boxes"][index]), boxes)
            if overlaps.size and overlaps.max() >= iou:
                used.add(candidates[int(overlaps.argmax())])
                true_positive += 1
            else:
                false_positive += 1
        false_negative += len(truth) - len(used)
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    return {"confidence_threshold": confidence, "iou_threshold": iou, "TP": true_positive, "FP": false_positive,
            "FN": false_negative, "precision": precision, "recall": recall,
            "F1": 2 * precision * recall / max(1e-12, precision + recall)}


def evaluate_detections(rows, predictions, class_names, confidence=.5, iou=.5):
    if not 0 <= confidence <= 1 or not 0 < iou <= 1:
        raise ValueError("Invalid evaluation thresholds")
    if set(predictions) != {row["id"] for row in rows}:
        raise ValueError("Every evaluation image, including empty images, must have a prediction record")
    images, annotations, results = [], [], []
    for row in rows:
        images.append({"id": row["id"], "width": row["width"], "height": row["height"]})
        for item in row["objects"]:
            x1, y1, x2, y2 = item["box"]
            annotations.append({"id": len(annotations) + 1, "image_id": row["id"], "category_id": item["label"],
                                "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1), "iscrowd": 0})
        prediction = predictions[row["id"]]
        for box, score, label in zip(prediction["boxes"], prediction["scores"], prediction["labels"]):
            x1, y1, x2, y2 = box
            results.append({"image_id": row["id"], "category_id": int(label), "score": float(score),
                            "bbox": [float(x1), float(y1), float(x2-x1), float(y2-y1)]})
    capture = io.StringIO()
    with redirect_stdout(capture):
        ground_truth = COCO()
        ground_truth.dataset = {"info": {}, "images": images, "annotations": annotations,
                                "categories": [{"id": i+1, "name": name} for i, name in enumerate(class_names)]}
        ground_truth.createIndex()
        if results:
            detected = ground_truth.loadRes(results)
        else:
            detected = COCO()
            detected.dataset = {**ground_truth.dataset, "annotations": []}
            detected.createIndex()
        evaluator = COCOeval(ground_truth, detected, "bbox")
        evaluator.params.imgIds = [row["id"] for row in rows]
        evaluator.params.catIds = list(range(1, len(class_names) + 1))
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    keys = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
            "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large")
    summary = {key: float(value) for key, value in zip(keys, evaluator.stats)}
    precisions = evaluator.eval["precision"]  # IoU x recall x class x area x maxDets.
    per_class = {}
    pr_curves = {}
    for i, name in enumerate(class_names):
        values = precisions[:, :, i, 0, -1]
        valid = values[values >= 0]
        at50 = precisions[0, :, i, 0, -1]
        per_class[name] = {"AP": float(valid.mean()) if valid.size else None,
                           "AP50": float(at50[at50 >= 0].mean()) if np.any(at50 >= 0) else None}
        pr_curves[name] = [float(v) if v >= 0 else None for v in at50]
    return {"summary": summary, "per_class": per_class,
            "fixed_threshold": fixed_threshold_counts(rows, predictions, confidence, iou),
            "PR50": {"recall": evaluator.params.recThrs.tolist(), "precision": pr_curves},
            "protocol": "Official pycocotools COCO bbox: IoU .50:.05:.95, 101 recall points, maxDets 1/10/100; values -1 denote undefined strata",
            "coco_log": capture.getvalue(), "images": len(rows)}
