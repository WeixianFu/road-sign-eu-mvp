import json

import pytest
import yaml

from roadsign.common.config import experiment
from roadsign.data.convert import prepare, yolo_line
from roadsign.data.mtsd import targets

POLICY = experiment("configs/experiment/baseline.yaml")["dataset"]


def sign(name, bbox, dummy=False, ambiguous=False):
    return {"label": name, "bbox": bbox, "properties": {"dummy": dummy, "ambiguous": ambiguous}}


def test_class_order():
    names = POLICY["names"]
    assert len(set(names)) == len(names) == 401
    assert names[3] == "other-sign"


def test_boundary_and_flags():
    a = {"xmin": -2, "xmax": 5, "ymin": 1, "ymax": 12}
    b = {"xmin": 98, "xmax": 100, "ymin": 1, "ymax": 10}
    image = {
        "width": 100,
        "height": 10,
        "objects": [
            sign("a", a, dummy=True),
            sign("a", a, ambiguous=True),
            sign("a", {"cross_boundary": {"left": b, "right": a}}),
        ],
    }
    assert list(targets(image, POLICY, {"a": 0, "other-sign": 3})) == [
        (3, [0, 1, 5, 9]),
        (0, [98, 1, 2, 9]),
        (0, [0, 1, 5, 9]),
    ]


def test_normalization():
    assert list(map(float, yolo_line(3, [10, 5, 40, 20], 100, 50).split())) == [
        3,
        0.3,
        0.3,
        0.4,
        0.4,
    ]


def test_prepare(tmp_path):
    root = tmp_path / "fully"
    (root / "splits").mkdir(parents=True)
    for split in ["train", "val"]:
        (root / "splits" / f"{split}.txt").write_text("copy\na" if split == "train" else "b")
        key = "a" if split == "train" else "b"
        (root / split / "images").mkdir(parents=True)
        (root / split / "annotations").mkdir()
        (root / split / "images" / f"{key}.jpg").touch()
        raw = {"width": 40, "height": 80, "objects": []}
        (root / split / "annotations" / f"{key}.json").write_text(json.dumps(raw))
    audit = tmp_path / "duplicates.json"
    audit.write_text(json.dumps([["fully/train/images/copy.jpg", "fully/val/images/b.jpg"]]))
    out = tmp_path / "converted"
    manifest = prepare(tmp_path, out, POLICY, audit)
    assert manifest["excluded_train_ids"] == ["copy"]
    assert manifest["train"]["empty"] == 1
    assert (out / "labels/train/a.txt").read_text() == ""
    assert (out / "images/train/a.jpg").is_file()
    assert yaml.safe_load((out / "data.yaml").read_text())["names"] == POLICY["names"]
    assert json.loads((out / "val.json").read_text())["images"][0]["file_name"] == "b.jpg"
    with pytest.raises(FileExistsError):
        prepare(tmp_path, out, POLICY, audit)
