import numpy as np


def confidence_metrics(evaluator):
    scores, hits = [], []
    for result in evaluator.evalImgs:
        if result and result["aRng"] == evaluator.params.areaRng[0]:
            scores.extend(result["dtScores"])
            hits.extend(result["dtMatches"][0] > 0)
    scores = np.asarray(scores)
    hits = np.asarray(hits, dtype=int)
    count = len(evaluator.cocoGt.anns)
    curve, calibration = [], []
    for i in range(101):
        selected = scores >= i / 100
        n = int(selected.sum())
        tp = int(hits[selected].sum())
        curve.append(
            {
                "threshold": i / 100,
                "precision": tp / n if n else None,
                "recall": tp / count,
                "f1": 2 * tp / (n + count),
            }
        )
    for i in range(10):
        mask = np.minimum((scores * 10).astype(int), 9) == i
        if mask.any():
            calibration.append(
                {
                    "lower": i / 10,
                    "count": int(mask.sum()),
                    "confidence": float(scores[mask].mean()),
                    "accuracy": float(hits[mask].mean()),
                }
            )
    error = sum(abs(r["confidence"] - r["accuracy"]) * r["count"] for r in calibration)
    return {
        "curve": curve,
        "calibration": calibration,
        "ece": error / len(scores) if scores.size else None,
        "best": max(curve, key=lambda row: row["f1"]),
    }
