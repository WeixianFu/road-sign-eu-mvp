import json
from pathlib import Path


def overlapping_train_ids(audit):
    groups = json.loads(Path(audit).read_text())
    return {
        Path(path).stem
        for group in groups
        if any(item.startswith("fully/val/") for item in group)
        for path in group
        if path.startswith("fully/train/")
    }


def targets(image, policy, label_ids):
    for obj in image["objects"]:
        flags = obj["properties"]
        if any(flags[key] for key in policy["exclude_properties"]):
            continue
        name = policy["ambiguous_label"] if flags["ambiguous"] else obj["label"]
        bbox = obj["bbox"]
        parts = bbox["cross_boundary"].values() if "cross_boundary" in bbox else [bbox]
        for part in parts:
            left = max(0, part["xmin"])
            top = max(0, part["ymin"])
            right = min(image["width"], part["xmax"])
            bottom = min(image["height"], part["ymax"])
            if right <= left or bottom <= top:
                raise ValueError(f"Invalid box for {obj['key']}")
            yield label_ids[name], [left, top, right - left, bottom - top]
