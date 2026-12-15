import argparse

from roadsign.common.config import experiment
from roadsign.training.yolo import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment/baseline.yaml")
    parser.add_argument("--dataset", default="data/mtsd401")
    parser.add_argument("--run", default="Experiments/baseline/run-001")
    args = parser.parse_args()
    config = experiment(args.config)

    from ultralytics import YOLO

    model = YOLO(config["model"]["weights"])
    train(model, config, args.dataset, args.run)


if __name__ == "__main__":
    main()
