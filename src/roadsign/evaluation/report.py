import csv
import json
from html import escape

import pyarrow as pa
import pyarrow.parquet as pq

from .visualization import gallery, plot_metrics


def export_report(output, summary, tables, rows, predictions, dataset):
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    images = json.loads((dataset / "val.json").read_text())["images"]
    for name, items in [
        ("images", images),
        ("ground_truth", rows),
        ("predictions", predictions),
    ]:
        pq.write_table(pa.Table.from_pylist(items), output / f"{name}.parquet")
    links = []
    for name, items in tables.items():
        if not items:
            continue
        with (output / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        links.append(f'<a href="{name}.csv">{name}</a>')
    plot_metrics(tables, output / "metrics.png")
    examples = gallery(dataset, images, rows, predictions, output)
    labels = {r["category_id"]: escape(r["name"]) for r in tables["classes"]}
    cards = [
        f'<figure><img src="{name}"><figcaption>{labels[gt]} → {labels.get(dt, "—")}</figcaption></figure>'
        for name, gt, dt in examples
    ]
    html = f"""<!doctype html><meta charset="utf-8"><title>MTSD evaluation</title>
    <style>body{{font:16px/1.7 system-ui;max-width:1100px;margin:auto}}img{{max-width:100%}}
    figure{{display:inline-block;width:30%;margin:1%;vertical-align:top}}</style>
    <h1>MTSD · {summary["input_resolution"]} px</h1>
    <p>COCO AP {summary["all_classes"]["AP"]:.2%} · Class-agnostic AP {summary["localization"]["AP"]:.2%}
    · Confidence {summary["config"]["operating_confidence"]} · <a href="summary.json">Summary</a></p>
    <img src="metrics.png"><p>{" · ".join(links)}</p>
    <h2>Spatial matching at IoU 0.5</h2><p>Ground truth (green) → prediction (orange)</p>
    {"".join(cards)}"""
    (output / "report.html").write_text(html)
