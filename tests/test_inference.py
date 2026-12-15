import json
from unittest.mock import Mock

from roadsign.common.config import experiment
from roadsign.inference.predict import predict


def test_original_coordinates(tmp_path):
    truth = {
        "images": [{"id": 4, "file_name": "a.jpg"}],
        "categories": [{"id": 0, "name": "stop"}],
    }
    (tmp_path / "val.json").write_text(json.dumps(truth))
    model = Mock(names={0: "stop"})
    result = Mock(path="val/a.jpg")
    result.boxes.data.tolist.return_value = [[1, 2, 4, 6, 0.9, 0]]
    model.predict.return_value = [result]
    predictions = predict(model, tmp_path, experiment("configs/experiment/baseline.yaml"))
    assert predictions == [
        {"image_id": 4, "category_id": 0, "bbox": [1, 2, 3, 4], "score": 0.9}
    ]
