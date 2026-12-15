# Global Traffic Sign Detection

The global branch family starts with an independent history. The original main,
re-phase and rebase2 branches are read-only references.

The baseline uses the 401 MTSD labels in their original project order, full images
at 640 pixels, YOLO26m and no horizontal flips. Keep datasets and outputs outside Git.

## Setup

Use Python 3.11–3.14 and uv. Run `uv sync --locked` for data preparation,
evaluation and CPU tests. Model commands additionally require the yolo extra.
See the [project guide](https://chatgpt.com/space/page_def235004a9081918891b1d5ecc4df9a).
