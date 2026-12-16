# Global Traffic Sign Detection

The global branch family starts with an independent history. The original main,
re-phase and rebase2 branches are read-only references.

The baseline uses the 401 MTSD labels in their original project order, full images
at 640 pixels, YOLO26m and no horizontal flips. Keep datasets and outputs outside Git.

## Setup

Use Python 3.11–3.14 and uv. Run `uv sync --locked` for data preparation,
evaluation and CPU tests. Model commands additionally require the yolo extra.
See the [project guide](https://chatgpt.com/space/page_def235004a9081918891b1d5ecc4df9a).

## Data preview

Run from the repository root. Use a new output directory each time. The source
contains `fully/{train,val}/{images,annotations}` and `fully/splits`.
The sibling audit directory contains `duplicate_images.json`.

```bash
uv run --locked python scripts/prepare.py --source ../data/MTSD/original --output data/preview --limit 24
uv run --locked pytest -q
```

The limit applies separately to train and val. The converter links JPEGs rather
than copying them. Regenerate the links on the machine that holds the originals.
The manifest fingerprints annotation bytes, IDs and policy, not JPEG contents.

The current conversion policy drops dummy boxes, assigns ambiguous signs to
other-sign, clips visible boxes and splits wrapped panorama boxes into two.
Remove exact train/val overlap from the training side only. Review the policy
before preparing the full dataset. The class order comes from
`main@c194abf:configs/mtsd_fully_v8_p1.yaml`.

## Baseline

After label review, prepare the complete splits using the same command without
`--limit`, with `--output data/mtsd401`. Training and model use require approval.
Run outputs are local. A new run needs a fresh directory.

```bash
uv run --locked --extra yolo python scripts/train.py --config configs/experiment/baseline.yaml
uv run --locked --extra yolo python scripts/predict.py --weights Experiments/baseline/run-001/weights/best.pt --output Experiments/baseline/run-001/predictions/val.json
uv run --locked python scripts/evaluate.py --predictions Experiments/baseline/run-001/predictions/val.json --output Experiments/baseline/run-001/evaluation/report.json
```

The evaluator reads original-image COCO boxes. It reports COCO AP with and
without categories, precision and recall at confidence 0.25 and IoU 0.5,
and a separate known-sign AP50 estimate using position-first matching.
The latter has not been cross-checked against the official MTSD evaluator.
Missing ground truth is excluded from class averages.

## Offline diagnostics

Count projected box sizes directly from validation labels. The equivalent side
is the square root of box area, scaled by input resolution over image long side.
Size bins describe geometry only. Wrapped signs contribute two boxes.

```bash
uv run --locked python scripts/sizes.py
uv run --locked --extra analysis pytest -q
```

Use a separate prediction cache per resolution. Keep the JSON and its
.meta.json together. The prediction command accepts --imgsz. Only inference
needs the yolo extra. Supply the original dataset with --source for attributes.

```bash
uv run --locked --extra analysis python scripts/report.py --imgsz 640 --source ../data/MTSD/original --predictions Experiments/640/val.json --output Experiments/640/report
uv run --locked --extra analysis python scripts/compare.py Experiments/640/report Experiments/1280/report
```

Open report.html with its adjacent files. AP uses cached detections and COCO
matching. TIDE gains are AP50 percentage points. Threshold diagnostics use
IoU 0.5 and micro counts. Confusion and conditional classification accuracy use
category-independent matches. ECE uses ten equal-width score bins on retained
predictions. The comparison counts gains and losses by the first run's size
bins and requires matching prediction metadata. Training-time Ultralytics
metrics have their own validation settings and should be checked separately.
