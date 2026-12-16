import argparse
import json
from pathlib import Path

from roadsign.evaluation.comparison import compare_reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_reports(args.before, args.after), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
