import pytest

from roadsign.evaluation.metrics import coco_metrics, known_class_ap50

SIGN = {"image_id": 1, "category_id": 0, "bbox": [1, 2, 10, 10]}
TRUTH = {
    "images": [{"id": 1}],
    "categories": [{"id": 0, "name": "stop"}, {"id": 1, "name": "other-sign"}],
    "annotations": [{**SIGN, "id": 1, "area": 100, "iscrowd": 0}],
}


def test_wrong_class_preserves_localization():
    pred = [{**SIGN, "score": 0.9, "category_id": 1}]
    assert coco_metrics(TRUTH, pred, use_categories=True)["AP50"] == 0
    assert coco_metrics(TRUTH, pred, use_categories=False)["AP50"] == pytest.approx(1)
    assert known_class_ap50(TRUTH, pred)["mAP50"] == 0


def test_empty_predictions():
    assert coco_metrics(TRUTH, [], use_categories=True)["AP"] == 0
    assert known_class_ap50(TRUTH, [])["mAP50"] == 0


def test_known_ap():
    pred = [{**SIGN, "score": 0.6}, {**SIGN, "score": 0.9, "bbox": [20, 20, 5, 5]}]
    assert known_class_ap50(TRUTH, pred)["mAP50"] == 0.5
    assert known_class_ap50(TRUTH, pred[:1])["mAP50"] == 1


def test_confidence_only_filters_operating_point():
    report = coco_metrics(TRUTH, [{**SIGN, "score": 0.1}], use_categories=True)
    assert report["AP50"] == pytest.approx(1)
    assert report["at_iou50"]["short_side_recall"] == {"<16": 0}
    assert report["at_iou50"]["recall"] == 0
