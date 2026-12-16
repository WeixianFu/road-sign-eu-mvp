import json
from collections import Counter


def paired_counts(before, after):
    previous = {row["id"]: row for row in before}
    counts = Counter()
    for row in after:
        old = previous.pop(row["id"])
        counts[old["input_size"], old["detected"], row["detected"]] += 1
    if previous:
        raise ValueError("Incomplete comparison")
    for size in sorted({key[0] for key in counts}):
        gained = counts[size, False, True]
        lost = counts[size, True, False]
        yield {
            "input_size": size,
            "gained": gained,
            "lost": lost,
            "net": gained - lost,
            "retained": counts[size, True, True],
            "missed_both": counts[size, False, False],
        }


def compare_reports(before, after):
    import pyarrow.parquet as pq

    reports = [json.loads((path / "summary.json").read_text()) for path in (before, after)]
    first, second = reports
    if (
        first["split_annotation_sha256"] != second["split_annotation_sha256"]
        or first["config"] != second["config"]
    ):
        raise ValueError("Dataset or evaluation config differs")
    for key in ["weights_sha256", "val_sha256", "ultralytics", "options"]:
        if first["run"][key] != second["run"][key]:
            raise ValueError(f"Prediction metadata differs: {key}")
    columns = ["id", "input_size", "detected"]
    rows = [
        pq.read_table(path / "ground_truth.parquet", columns=columns).to_pylist()
        for path in (before, after)
    ]
    return {
        "resolutions": [report["input_resolution"] for report in reports],
        "groups": list(paired_counts(*rows)),
    }
