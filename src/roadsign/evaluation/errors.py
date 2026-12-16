from tidecv import TIDE, Data


def run_tide(truth, predictions):
    gt, dt = Data("val"), Data("model")
    for image in truth["images"]:
        gt.add_image(image["id"], image["file_name"])
    for obj in truth["annotations"]:
        gt.add_ground_truth(obj["image_id"], obj["category_id"], box=obj["bbox"])
    for pred in predictions:
        dt.add_detection(pred["image_id"], pred["category_id"], pred["score"], box=pred["bbox"])
    tide = TIDE()
    run = tide.evaluate(gt, dt, mode=TIDE.BOX)
    kinds = list(run.error_dict)
    if sum(e.short_name == "Miss" for e in run.errors) == len(truth["annotations"]):
        kinds = [kind for kind in kinds if kind.short_name != "Miss"]
    gains = run.fix_main_errors(error_types=kinds)
    return [
        {
            "error": kind.short_name,
            "count": len(items),
            "delta_AP50_pp": float(gains[kind]) if kind in gains else None,
        }
        for kind, items in run.error_dict.items()
    ]
