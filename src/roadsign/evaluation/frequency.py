from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .size import group


def breakdown(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for values, items in sorted(groups.items()):
        located = sum(r["localized"] for r in items)
        yield dict(
            zip(keys, values),
            count=len(items),
            recall=mean(r["detected"] for r in items),
            localization_recall=located / len(items),
            classification_accuracy=sum(r["correct"] for r in items) / located
            if located
            else None,
        )


def class_metrics(evaluator, counts, rows, predictions, threshold, bins):
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    predicted = Counter(p["category_id"] for p in predictions if p["score"] >= threshold)
    gt = Counter(r["category_id"] for r in rows)
    found = Counter(r["category_id"] for r in rows if r["detected"])
    for index, label in enumerate(evaluator.params.catIds):
        ap = precision[:, :, index]
        yield {
            "category_id": int(label),
            "name": evaluator.cocoGt.cats[label]["name"],
            "train": counts[label],
            "val": gt[label],
            "frequency": group(counts[label], bins),
            "AP": float(ap.mean()) if gt[label] else None,
            "AP50": float(ap[0].mean()) if gt[label] else None,
            "precision": found[label] / predicted[label] if predicted[label] else None,
            "recall": found[label] / gt[label] if gt[label] else None,
        }


def frequency_metrics(classes):
    groups = defaultdict(list)
    for row in classes:
        if row["val"]:
            groups[row["frequency"]].append(row)
    for name, items in groups.items():
        scores = [r["AP"] for r in items]
        yield {
            "frequency": name,
            "classes": len(items),
            "macro_AP": mean(scores),
            "weighted_AP": float(np.average(scores, weights=[r["val"] for r in items])),
        }
