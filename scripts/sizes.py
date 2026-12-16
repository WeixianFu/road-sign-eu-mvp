import argparse
import json
from pathlib import Path

from roadsign.common.config import read_yaml
from roadsign.evaluation.size import simulate_input_sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/mtsd401"))
    parser.add_argument("--config", default="configs/evaluation/default.yaml")
    args = parser.parse_args()
    config = read_yaml(args.config)
    truth = json.loads((args.dataset / "val.json").read_text())
    rows = simulate_input_sizes(truth, config["resolutions"], config["input_bins"])
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
