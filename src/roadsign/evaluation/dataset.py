import json
from collections import Counter, defaultdict
from pathlib import Path

from roadsign.data.mtsd import targets

from .size import box_size, group, input_size


def training_counts(dataset):
    return Counter(
        int(line.split()[0])
        for path in (dataset / "labels/train").glob("*.txt")
        for line in path.read_text().splitlines()
        if line.strip()
    )


def attributes(image, objects, source, policy):
    path = source / "fully/val/annotations" / Path(image["file_name"]).with_suffix(".json")
    raw = json.loads(path.read_text())
    ids = {name: i for i, name in enumerate(policy["names"])}
    boxes = iter(objects)
    for obj in raw["objects"]:
        for label, box in targets({**raw, "objects": [obj]}, policy, ids):
            gt = next(boxes)
            if (label, box) != (gt["category_id"], gt["bbox"]):
                raise ValueError(f"Annotation mismatch in {path}")
            flags = obj["properties"]
            yield {
                "panorama": raw["ispano"],
                "occluded": flags["occluded"],
                "truncated": flags["out-of-frame"],
                "ambiguous": flags["ambiguous"],
                "object_key": obj["key"],
            }
    if next(boxes, None) is not None:
        raise ValueError(f"Unmatched annotations in {path}")


def objects_by_image(truth):
    objects = defaultdict(list)
    for obj in truth["annotations"]:
        objects[obj["image_id"]].append(obj)
    return objects


def describe_objects(truth, counts, config, resolution, source, policy):
    grouped = objects_by_image(truth)
    for image in truth["images"]:
        objects = grouped[image["id"]]
        flags = attributes(image, objects, source, policy) if source else [{}] * len(objects)
        for obj, attrs in zip(objects, flags, strict=True):
            x, y, w, h = obj["bbox"]
            size = input_size(obj["bbox"], image, resolution)
            yield dict(
                **obj,
                **attrs,
                input_px=size,
                input_size=group(size, config["input_bins"]),
                original_size=group(box_size(obj["bbox"]), config["original_bins"]),
                frequency=group(counts[obj["category_id"]], config["frequency_bins"]),
                density=group(len(objects), [2, 5, 10]),
                aspect=group(image["width"] / image["height"], [1, 1.5, 2]),
                position=group((x + w / 2) / image["width"], [1 / 3, 2 / 3]),
                center_y=(y + h / 2) / image["height"],
            )
