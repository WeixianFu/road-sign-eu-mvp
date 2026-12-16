import json
from pathlib import Path


def detections(image_id, rows):
    for x1, y1, x2, y2, score, label in rows:
        yield {
            "image_id": image_id,
            "category_id": int(label),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": score,
        }


def predict(model, dataset, config, timings=None):
    truth = json.loads((dataset / "val.json").read_text())
    names = {c["id"]: c["name"] for c in truth["categories"]}
    if model.names != names:
        raise ValueError("Model and validation class IDs differ")
    ids = {image["file_name"]: image["id"] for image in truth["images"]}
    options = config["evaluation"]
    results = model.predict(
        source=str(dataset / "images" / "val"),
        imgsz=config["train"]["imgsz"],
        conf=options["confidence"],
        max_det=options["max_detections"],
        stream=True,
        verbose=False,
    )
    predictions = []
    for result in results:
        if timings is not None:
            for stage, ms in result.speed.items():
                timings[stage] = timings.get(stage, 0) + ms / len(truth["images"])
        image_id = ids.pop(Path(result.path).name)
        predictions.extend(detections(image_id, result.boxes.data.tolist()))
    if ids:
        raise ValueError(f"Missing predictions for {len(ids)} images")
    return predictions
