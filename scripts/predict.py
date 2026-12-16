import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from roadsign.common.config import experiment
from roadsign.inference.predict import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment/baseline.yaml")
    parser.add_argument("--dataset", type=Path, default=Path("data/mtsd401"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from ultralytics import YOLO

    config = experiment(args.config)
    if args.imgsz:
        config["train"]["imgsz"] = args.imgsz
    timings = {}
    predictions = predict(YOLO(args.weights), args.dataset, config, timings)
    metadata = {
        "imgsz": config["train"]["imgsz"],
        "options": config["evaluation"],
        "ultralytics": version("ultralytics"),
        "mean_ms": timings,
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256((args.dataset / "val.json").read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(predictions, file)
    with args.output.with_suffix(".meta.json").open("x") as file:
        json.dump(metadata, file, indent=2)


if __name__ == "__main__":
    main()
