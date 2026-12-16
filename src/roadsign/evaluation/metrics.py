from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import iou


def evaluate_coco(truth, predictions, *, use_categories):
    gt = COCO()
    gt.dataset = deepcopy(truth)
    if not use_categories:
        gt.dataset["categories"] = [{"id": 0, "name": "sign"}]
        for obj in gt.dataset["annotations"]:
            obj["category_id"] = 0
        predictions = [dict(pred, category_id=0) for pred in predictions]
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(deepcopy(predictions))
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


def coco_metrics(truth, predictions, *, use_categories, threshold=0.25):
    evaluator = evaluate_coco(truth, predictions, use_categories=use_categories)
    return summarize(evaluator, threshold)


def summarize(evaluator, threshold):
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100"]
    metrics = {
        key: float(value) if value >= 0 else None for key, value in zip(keys, evaluator.stats)
    }

    metrics["at_iou50"] = operating_point(evaluator, threshold)
    return metrics


def operating_point(evaluator, threshold):
    counts, found = Counter(), Counter()
    predicted = 0
    for result in evaluator.evalImgs:
        if not result or result["aRng"] != evaluator.params.areaRng[0]:
            continue
        predicted += sum(score >= threshold for score in result["dtScores"])
        for gt_id, match in zip(result["gtIds"], result["gtMatches"][0]):
            side = min(evaluator.cocoGt.anns[gt_id]["bbox"][2:])
            group = ("<16", "16-31", "32-63", "64+")[
                int(np.searchsorted([16, 32, 64], side, side="right"))
            ]
            counts[group] += 1
            if match and evaluator.cocoDt.anns[match]["score"] >= threshold:
                found[group] += 1
    tp = sum(found.values())
    total = sum(counts.values())
    return {
        "f1": 2 * tp / (predicted + total) if predicted + total else None,
        "confidence": threshold,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / total if total else None,
        "false_positives_per_image": (predicted - tp) / len(evaluator.params.imgIds),
        "short_side_recall": {group: found[group] / n for group, n in counts.items()},
        "ground_truth_counts": dict(counts),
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
