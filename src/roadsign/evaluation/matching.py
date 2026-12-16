from collections import Counter


def matches(evaluator, threshold):
    pairs = {}
    for result in evaluator.evalImgs:
        if not result or result["aRng"] != evaluator.params.areaRng[0]:
            continue
        for gt, pred in zip(result["gtIds"], result["gtMatches"][0]):
            if pred and evaluator.cocoDt.anns[pred]["score"] >= threshold:
                pairs[gt] = int(pred) - 1
    return pairs


def outcome(obj, predictions, aware, spatial):
    key = obj["id"]
    index = spatial.get(key)
    label = predictions[index]["category_id"] if index is not None else None
    return {
        "detected": key in aware,
        "localized": index is not None,
        "predicted": label,
        "correct": label == obj["category_id"],
        "prediction_index": index,
    }


def confusion_pairs(rows):
    counts = Counter((r["category_id"], r["predicted"]) for r in rows)
    return [{"actual": a, "predicted": b, "count": n} for (a, b), n in counts.most_common()]
