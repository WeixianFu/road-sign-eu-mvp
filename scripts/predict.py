import argparse
import json
from pathlib import Path

from roadsign.common.config import experiment
from roadsign.inference.predict import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment/baseline.yaml")
    parser.add_argument("--dataset", type=Path, default=Path("data/mtsd401"))
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from ultralytics import YOLO

    predictions = predict(YOLO(args.weights), args.dataset, experiment(args.config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(predictions, file)


if __name__ == "__main__":
    main()
