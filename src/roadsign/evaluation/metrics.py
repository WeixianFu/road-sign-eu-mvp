from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import iou


def coco_metrics(truth, predictions, *, use_categories):
    gt = COCO()
    gt.dataset = deepcopy(truth)
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(deepcopy(predictions))
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.useCats = int(use_categories)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    return {
        key: float(value) if value >= 0 else None for key, value in zip(keys, evaluator.stats)
    }


def average_precision(hits, count):
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].sum() / count) if hits else 0.0


def known_class_ap50(truth, predictions):
    other = next(c["id"] for c in truth["categories"] if c["name"] == "other-sign")
    remaining = defaultdict(list)
    counts = Counter()
    for obj in truth["annotations"]:
        remaining[obj["image_id"]].append(obj)
        if obj["category_id"] != other:
            counts[obj["category_id"]] += 1

    hits = defaultdict(list)
    for pred in sorted(predictions, key=lambda p: p["score"], reverse=True):
        candidates = remaining[pred["image_id"]]
        matched = None
        if candidates:
            boxes = [item["bbox"] for item in candidates]
            overlaps = iou([pred["bbox"]], boxes, [0] * len(boxes))[0]
            best = int(overlaps.argmax())
            if overlaps[best] > 0.5:
                matched = candidates.pop(best)["category_id"]
        label = pred["category_id"]
        if matched != other and label != other:
            hits[label].append(matched == label)

    scores = {label: average_precision(hits[label], n) for label, n in counts.items()}
    return {
        "mAP50": float(np.mean(list(scores.values()))) if scores else None,
        "classes": len(scores),
        "AP50_by_id": scores,
    }
