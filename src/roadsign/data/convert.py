import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from roadsign.data.mtsd import overlapping_train_ids, targets


def yolo_line(label, box, width, height):
    x, y, w, h = box
    values = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
    return str(label) + " " + " ".join(f"{v:.9f}" for v in values)


def coco_box(box_id, image_id, label, box):
    return {
        "id": box_id,
        "image_id": image_id,
        "category_id": label,
        "bbox": box,
        "area": box[2] * box[3],
        "iscrowd": 0,
    }


def convert_split(source, ids, output, policy, digest):
    split = source.name
    images = output / "images" / split
    labels = output / "labels" / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    stats = Counter(images=len(ids), boxes=0, empty=0, source_boxes=0, wrapped=0, dummy=0)
    records, annotations = [], []
    label_ids = {name: i for i, name in enumerate(policy["names"])}

    for index, key in enumerate(ids, 1):
        photo = (source / "images" / f"{key}.jpg").resolve(strict=True)
        raw = (source / "annotations" / f"{key}.json").read_bytes()
        digest.update(f"{split}/{key}".encode() + raw)
        image = json.loads(raw)
        width, height = image["width"], image["height"]
        objects = image["objects"]
        stats["source_boxes"] += len(objects)
        stats["dummy"] += sum(obj["properties"]["dummy"] for obj in objects)
        stats["wrapped"] += sum("cross_boundary" in obj["bbox"] for obj in objects)
        boxes = list(targets(image, policy, label_ids))
        lines = [yolo_line(label, box, width, height) for label, box in boxes]
        stats["boxes"] += len(lines)
        stats["empty"] += not lines
        (images / photo.name).symlink_to(photo)
        (labels / f"{key}.txt").write_text("\n".join(lines))
        if split == "val":
            records.append(
                {"id": index, "file_name": photo.name, "width": width, "height": height}
            )

            for label, box in boxes:
                annotations.append(coco_box(len(annotations) + 1, index, label, box))
    if split == "val":
        categories = [{"id": i, "name": name} for name, i in label_ids.items()]
        truth = {"images": records, "annotations": annotations, "categories": categories}
        (output / "val.json").write_text(json.dumps(truth))
    return stats


def prepare(root, output, policy, audit, limit=None):
    root = Path(root).resolve() / "fully"
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    excluded = overlapping_train_ids(audit)
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode())
    manifest = {"excluded_train_ids": sorted(excluded), "policy": policy, "limit": limit}
    data = {"path": str(output), "names": policy["names"]}

    for split in policy["splits"]:
        ids = (root / "splits" / f"{split}.txt").read_text().splitlines()
        if split == "train":
            ids = [key for key in ids if key not in excluded]
        ids = ids[:limit]
        data[split] = f"images/{split}"
        manifest[split] = convert_split(root / split, ids, output, policy, digest)

    manifest["split_annotation_sha256"] = digest.hexdigest()
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return manifest
