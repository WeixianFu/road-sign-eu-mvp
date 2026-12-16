import json

import pytest

from roadsign.common.config import read_yaml
from roadsign.evaluation.confidence import confidence_metrics
from roadsign.evaluation.matching import matches
from roadsign.evaluation.metrics import evaluate_coco
from roadsign.evaluation.size import input_size, simulate_input_sizes

IMAGE = {"id": 1, "width": 3840, "height": 2160, "file_name": "a.jpg"}
BOX = {"image_id": 1, "category_id": 0, "bbox": [1, 1, 24, 96]}
TRUTH = {
    "images": [IMAGE],
    "annotations": [dict(BOX, id=1, area=2304, iscrowd=0)],
    "categories": [{"id": 0, "name": "stop"}, {"id": 1, "name": "other-sign"}],
}


def test_size_transitions():
    assert input_size(BOX["bbox"], IMAGE, 640) == 8
    rows = simulate_input_sizes(TRUTH, [640, 1280], [8, 16, 32])
    assert rows[1] == {
        "source": 640,
        "target": 1280,
        "before": "[8,16)",
        "after": "[16,32)",
        "count": 1,
        "share": 1,
    }


def test_duplicate_and_threshold():
    predictions = [dict(BOX, score=0.2), dict(BOX, score=0.7)]
    evaluator = evaluate_coco(TRUTH, predictions, use_categories=True)
    assert matches(evaluator, 0.7) == {1: 1}
    assert not matches(evaluator, 0.8)
    result = confidence_metrics(evaluator)
    assert result["best"]["f1"] == 1
    assert result["ece"] == pytest.approx(0.25)
    assert result["curve"][0]["precision"] == 0.5


@pytest.mark.parametrize("label,error", [(None, "Miss"), (1, "Cls"), (0, "Dupe")])
def test_report(tmp_path, label, error):
    pytest.importorskip("tidecv")
    pq = pytest.importorskip("pyarrow.parquet")
    from PIL import Image

    from roadsign.evaluation.analysis import analyze
    from roadsign.evaluation.report import export_report

    (tmp_path / "labels/train").mkdir(parents=True)
    (tmp_path / "labels/train/a.txt").write_text("0 0.2 0.1 0.2 0.2")
    (tmp_path / "images/val").mkdir(parents=True)
    Image.new("RGB", (3840, 2160)).save(tmp_path / "images/val/a.jpg")
    (tmp_path / "val.json").write_text(json.dumps(TRUTH))
    manifest = {"policy": {}, "split_annotation_sha256": "abc", "train": {"boxes": 1}}
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest))
    preds = [] if label is None else [dict(BOX, category_id=label, score=0.95)]
    if label == 0:
        preds.append(dict(BOX, score=0.6))
    config = read_yaml("configs/evaluation/default.yaml")
    summary, tables, rows = analyze(tmp_path, preds, config, 640)
    assert tables["classes"][1]["AP"] is None
    assert next(r for r in tables["errors"] if r["error"] == error)["count"] == 1
    assert rows[0]["localized"] == (label is not None)
    assert rows[0]["detected"] == (label == 0)
    output = tmp_path / "report"
    export_report(output, summary, tables, rows, preds, tmp_path)
    assert pq.read_table(output / "ground_truth.parquet").num_rows == 1
    assert (output / "report.html").exists()


def test_paired_counts_use_original_size_group():
    from roadsign.evaluation.comparison import paired_counts

    before = [{"id": i, "input_size": "small", "detected": i < 2} for i in range(4)]
    after = [
        {"id": i, "input_size": "large", "detected": i % 2 == 0} for i in reversed(range(4))
    ]
    assert list(paired_counts(before, after)) == [
        {
            "input_size": "small",
            "gained": 1,
            "lost": 1,
            "net": 0,
            "retained": 1,
            "missed_both": 1,
        }
    ]
