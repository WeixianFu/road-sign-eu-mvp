from pathlib import Path

import yaml


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def experiment(path):
    path = Path(path)
    root = path.parent.parent
    config = read_yaml(path)
    for section in ("dataset", "model", "evaluation"):
        config[section] = read_yaml(root / section / f"{config[section]}.yaml")
    names = root / "dataset" / config["dataset"]["names"]
    config["dataset"]["names"] = names.read_text().splitlines()
    return config
