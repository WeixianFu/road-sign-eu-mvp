import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import yaml


def train(model, config, dataset, run):
    dataset = Path(dataset).resolve()
    run = Path(run).resolve()
    manifest = dataset / "dataset_manifest.json"
    if json.loads(manifest.read_text())["policy"] != config["dataset"]:
        raise ValueError("Dataset and experiment label policies differ")
    run.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(manifest, run / manifest.name)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    environment = {
        "python": platform.python_version(),
        "ultralytics": version("ultralytics"),
        "torch": version("torch"),
    }
    (run / "environment.json").write_text(json.dumps(environment, indent=2))
    return model.train(
        data=str(dataset / "data.yaml"),
        project=str(run.parent),
        name=run.name,
        exist_ok=True,
        **config["train"],
    )
