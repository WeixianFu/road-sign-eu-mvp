import argparse
import hashlib
import json
from pathlib import Path

from roadsign.common.config import read_yaml
from roadsign.evaluation.analysis import analyze
from roadsign.evaluation.report import export_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/mtsd401"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="configs/evaluation/default.yaml")
    parser.add_argument("--imgsz", type=int, required=True)
    args = parser.parse_args()
    config = read_yaml(args.config)
    predictions = json.loads(args.predictions.read_text())
    metadata = args.predictions.with_suffix(".meta.json")
    run = json.loads(metadata.read_text()) if metadata.exists() else {}
    if run.get("imgsz", args.imgsz) != args.imgsz:
        parser.error("Input resolution differs from prediction metadata")
    fingerprint = hashlib.sha256((args.dataset / "val.json").read_bytes()).hexdigest()
    if run.get("val_sha256", fingerprint) != fingerprint:
        parser.error("Validation annotations differ from prediction metadata")
    summary, tables, rows = analyze(args.dataset, predictions, config, args.imgsz, args.source)
    summary["run"] = run
    export_report(args.output, summary, tables, rows, predictions, args.dataset)


if __name__ == "__main__":
    main()
