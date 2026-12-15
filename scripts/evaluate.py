import argparse
import json
from pathlib import Path

from roadsign.evaluation.metrics import coco_metrics, known_class_ap50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/mtsd401"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = json.loads((args.dataset / "val.json").read_text())
    predictions = json.loads(args.predictions.read_text())
    report = {
        "all_classes": coco_metrics(truth, predictions, use_categories=True),
        "localization": coco_metrics(truth, predictions, use_categories=False),
        "known_classes": known_class_ap50(truth, predictions),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
