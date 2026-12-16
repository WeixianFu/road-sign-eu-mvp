from bisect import bisect_right
from collections import Counter
from contextlib import redirect_stdout
from copy import copy
from io import StringIO
from itertools import pairwise
from math import sqrt

import numpy as np
from pycocotools.cocoeval import COCOeval


def group(value, bins):
    index = bisect_right(bins, value)
    left = bins[index - 1] if index else 0
    return f"[{left},{bins[index]})" if index < len(bins) else f"[{left},∞)"


def box_size(box):
    return sqrt(box[2] * box[3])


def input_size(box, image, resolution):
    return box_size(box) * resolution / max(image["width"], image["height"])


def simulate_input_sizes(truth, resolutions, bins):
    images = {image["id"]: image for image in truth["images"]}
    transitions = Counter()
    for obj in truth["annotations"]:
        image = images[obj["image_id"]]
        sizes = [group(input_size(obj["bbox"], image, r), bins) for r in resolutions]
        for resolution, size in zip(resolutions, sizes):
            transitions[resolution, sizes[0], size] += 1
    return [
        {
            "source": resolutions[0],
            "target": r,
            "before": a,
            "after": b,
            "count": n,
            "share": n / len(truth["annotations"]),
        }
        for (r, a, b), n in transitions.items()
    ]


def scaled_areas(data, resolution):
    scaled = copy(data)
    scaled.anns = {}
    for key, obj in data.anns.items():
        image = data.imgs[obj["image_id"]]
        side = (
            input_size(obj["bbox"], image, resolution) if resolution else box_size(obj["bbox"])
        )
        scaled.anns[key] = {**obj, "area": side**2}
    return scaled


def size_ap(evaluator, bins, resolution=None):
    gt = scaled_areas(evaluator.cocoGt, resolution)
    dt = scaled_areas(evaluator.cocoDt, resolution)
    edges = [0, *bins, float("inf")]
    ranges = [[a * a, np.nextafter(b * b, 0)] for a, b in pairwise(edges)]
    by_class = []
    for label in evaluator.params.catIds:
        images = set(gt.catToImgs[label])
        if not images:
            continue
        images.update(dt.catToImgs[label])
        subset = COCOeval(gt, dt, "bbox")
        subset.params.imgIds = sorted(images)
        subset.params.catIds = [label]
        subset.params.areaRng = ranges
        subset.params.maxDets = [100]
        with redirect_stdout(StringIO()):
            subset.evaluate()
            subset.accumulate()
        by_class.append(subset.eval["precision"][:, :, 0, :, -1])
    precision = np.stack(by_class)
    scores = {}
    for index, lower in enumerate(edges[:-1]):
        values = precision[:, :, :, index]
        if (values >= 0).any():
            first = values[:, 0, :]
            scores[group(lower, bins)] = {
                "AP": float(values[values >= 0].mean()),
                "AP50": float(first[first >= 0].mean()),
            }
    return scores
