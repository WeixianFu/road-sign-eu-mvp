import argparse
from pathlib import Path

from roadsign.common.config import experiment
from roadsign.data.convert import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment/baseline.yaml")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    audit = args.audit or args.source.parent / "audit" / "duplicate_images.json"
    config = experiment(args.config)
    manifest = prepare(args.source, args.output, config["dataset"], audit, args.limit)
    for split in config["dataset"]["splits"]:
        print(split, dict(manifest[split]))


if __name__ == "__main__":
    main()
