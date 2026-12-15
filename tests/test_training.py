import json
from unittest.mock import Mock

import pytest

from roadsign.common.config import experiment
from roadsign.training.yolo import train


def test_baseline(tmp_path, monkeypatch):
    config = experiment("configs/experiment/baseline.yaml")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = dataset / "dataset_manifest.json"
    manifest.write_text(json.dumps({"policy": config["dataset"]}))
    run = tmp_path / "run"
    model = Mock()
    monkeypatch.setattr("roadsign.training.yolo.version", lambda name: "test")
    train(model, config, dataset, run)
    model.train.assert_called_once_with(
        data=str(dataset / "data.yaml"),
        project=str(tmp_path),
        name="run",
        exist_ok=True,
        imgsz=640,
        epochs=100,
        fliplr=0.0,
    )
    assert (run / manifest.name).read_bytes() == manifest.read_bytes()
    with pytest.raises(FileExistsError):
        train(model, config, dataset, run)
