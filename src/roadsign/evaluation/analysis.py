import json
from pathlib import Path

from .confidence import confidence_metrics
from .dataset import describe_objects, training_counts
from .errors import run_tide
from .frequency import breakdown, class_metrics, frequency_metrics
from .matching import confusion_pairs, matches, outcome
from .metrics import evaluate_coco, known_class_ap50, summarize
from .size import simulate_input_sizes, size_ap


def analyze(dataset: Path, predictions, config, resolution, source=None):
    truth = json.loads((dataset / "val.json").read_text())
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    counts = training_counts(dataset)
    if sum(counts.values()) != manifest["train"]["boxes"]:
        raise ValueError("Training labels do not match dataset manifest")
    threshold = config["operating_confidence"]
    spatial = evaluate_coco(truth, predictions, use_categories=False)
    aware = evaluate_coco(truth, predictions, use_categories=True)
    localized = matches(spatial, threshold)
    detected = matches(aware, threshold)
    objects = describe_objects(truth, counts, config, resolution, source, manifest["policy"])
    rows = [{**r, **outcome(r, predictions, detected, localized)} for r in objects]
    classes = list(
        class_metrics(aware, counts, rows, predictions, threshold, config["frequency_bins"])
    )
    confidence = confidence_metrics(aware)
    summary = {
        "all_classes": summarize(aware, threshold),
        "localization": summarize(spatial, threshold),
        "known_classes": known_class_ap50(truth, predictions),
        "input_resolution": resolution,
        "config": config,
        "split_annotation_sha256": manifest["split_annotation_sha256"],
        "best_micro_f1": confidence["best"],
        "ece_iou50": confidence["ece"],
    }
    dimensions = ["original_size", "input_size", "frequency", "density", "position", "aspect"]
    if source:
        dimensions.extend(["occluded", "truncated", "ambiguous", "panorama"])
    tables = {key: list(breakdown(rows, key)) for key in dimensions}
    for dimension, bins, scale in [
        ("input_size", config["input_bins"], resolution),
        ("original_size", config["original_bins"], None),
    ]:
        scores = size_ap(aware, bins, scale)
        for item in tables[dimension]:
            item.update(scores[item[dimension]])
    tables.update(
        classes=classes,
        frequency_ap=list(frequency_metrics(classes)),
        size_frequency=list(breakdown(rows, "input_size", "frequency")),
        transitions=simulate_input_sizes(truth, config["resolutions"], config["input_bins"]),
        confusion=confusion_pairs(rows),
        errors=run_tide(truth, predictions),
        thresholds=confidence["curve"],
        calibration=confidence["calibration"],
    )
    return summary, tables, rows
