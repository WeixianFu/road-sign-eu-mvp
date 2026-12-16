import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def plot_metrics(tables, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    size, error, curve, calibration = axes.flat
    groups = sorted(
        tables["input_size"], key=lambda r: float(r["input_size"][1:].split(",")[0])
    )
    for metric in ["localization_recall", "recall"]:
        size.plot(
            [r["input_size"] for r in groups], [r[metric] for r in groups], "o-", label=metric
        )
    size.set(xlabel="Input equivalent side (px)", ylabel="Recall at IoU 0.5", ylim=(0, 1.05))
    size.legend()
    errors = [r for r in tables["errors"] if r["delta_AP50_pp"] is not None]
    error.bar([r["error"] for r in errors], [r["delta_AP50_pp"] for r in errors])
    error.set(ylabel="TIDE oracle gain (AP50 points)")
    for metric in ["precision", "recall", "f1"]:
        curve.plot(
            [r["threshold"] for r in tables["thresholds"]],
            [r[metric] for r in tables["thresholds"]],
            label=metric,
        )
    curve.set(xlabel="Confidence threshold", ylabel="Micro score")
    curve.legend()
    calibration.plot([0, 1], [0, 1], "--", color="gray")
    calibration.plot(
        [r["confidence"] for r in tables["calibration"]],
        [r["accuracy"] for r in tables["calibration"]],
        "o-",
    )
    calibration.set(xlabel="Mean confidence", ylabel="Observed precision")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gallery(dataset, images, rows, predictions, output):
    files = {im["id"]: im["file_name"] for im in images}
    examples = []
    for kind, localized in [("missed", False), ("confused", True)]:
        candidates = [r for r in rows if not r["correct"] and r["localized"] == localized]
        for row in candidates[:6]:
            with Image.open(dataset / "images/val" / files[row["image_id"]]) as image:
                x, y, w, h = row["bbox"]
                pad = max(64, w, h)
                crop = image.crop((x - pad, y - pad, x + w + pad, y + h + pad))
            draw = ImageDraw.Draw(crop)
            draw.rectangle((pad, pad, pad + w, pad + h), outline="lime", width=2)
            if localized:
                a, b, c, d = predictions[row["prediction_index"]]["bbox"]
                left, top = a - x + pad, b - y + pad
                draw.rectangle((left, top, left + c, top + d), outline="orange", width=2)
            name = f"{kind}-{row['id']}.jpg"
            crop.thumbnail((420, 420))
            crop.save(output / name)
            examples.append((name, row["category_id"], row["predicted"]))
    return examples
