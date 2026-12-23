"""COCO person metrics and confidence tuning from the same ranked matches."""

import contextlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def load_gt(path, frames, name_map=None):
    name_map = name_map or {}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    (person,) = [
        c["id"] for c in data["categories"] if c["name"].strip().lower() == "person"
    ]
    by_name = {
        im["file_name"].replace(chr(92), "/").removeprefix("./"): im
        for im in data["images"]
    }
    if len(by_name) != len(data["images"]) or len(
        set(im["id"] for im in by_name.values())
    ) != len(by_name):
        raise ValueError("Duplicate COCO image name or ID")
    names = Counter(Path(f["file_name"]).name for f in frames)
    matched = {}
    for i, f in enumerate(frames):
        key = name_map.get(f["file_name"], f["file_name"])
        im = by_name.get(key)
        if im is None and names[Path(key).name] == 1:
            im = by_name.get(Path(key).name)
        if im is None:
            continue
        if [im["width"], im["height"]] != [f["width"], f["height"]]:
            raise ValueError(f"Annotation size mismatch for {key}")
        if im["id"] in matched:
            raise ValueError("Ambiguous ground-truth mapping")
        matched[im["id"]] = i
        f["coco_image_id"] = im["id"]
        for tag in ("occlusion", "distance", "lighting_condition"):
            if tag in im:
                f[tag] = im[tag]
    if not matched:
        raise ValueError("No matching COCO file_name. Check paths against run.json")
    labels = {i: [] for i in matched.values()}
    for a in data["annotations"]:
        if a["category_id"] != person or a["image_id"] not in matched:
            continue
        i = matched[a["image_id"]]
        x, y, w, h = map(float, a["bbox"])
        if not (
            0 <= x < x + w <= frames[i]["width"] + 0.001
            and 0 <= y < y + h <= frames[i]["height"] + 0.001
        ):
            raise ValueError(f"Invalid box on {frames[i]['file_name']}: {a['bbox']}")
        attrs = a.get("attributes") or {}
        labels[i].append(
            dict(
                bbox=[x, y, w, h],
                area=w * h,
                iscrowd=int(bool(a.get("iscrowd", attrs.get("iscrowd", 0)))),
                distance=a.get("distance", attrs.get("distance")),
                occlusion=a.get("occlusion", a.get("occluded", attrs.get("occluded"))),
            )
        )
    return labels


def ratios(tp, fp, fn):
    def div(x, y):
        return x / y if y else None

    return dict(
        TP=tp,
        FP=fp,
        FN=fn,
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        F1=div(2 * tp, 2 * tp + fp + fn),
    )


def evaluate(frames, labels, preds, threshold, tune=False):
    cats = [dict(id=1, name="person")]
    ims = [dict(id=i + 1) for i in labels]
    gt, dt = COCO(), COCO()
    truth, detections = [], []
    for i, boxes in labels.items():
        for box in boxes:
            truth.append(dict(**box, image_id=i + 1, category_id=1, id=len(truth) + 1))
        for p in preds[i]:
            x, y, r, b = p["bbox"]
            detections.append(
                dict(
                    image_id=i + 1,
                    category_id=1,
                    id=len(detections) + 1,
                    bbox=[x, y, r - x, b - y],
                    area=(r - x) * (b - y),
                    score=p["confidence"],
                )
            )
    with contextlib.redirect_stdout(io.StringIO()):
        for obj, anns in [(gt, truth), (dt, detections)]:
            obj.dataset = dict(categories=cats, images=ims, annotations=anns)
            obj.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    # First area range, IoU 0.50. COCO ignores crowd matches and caps at 100.
    ranked, people = [], []
    for item in ev.evalImgs[: len(ims)]:
        if item is None:
            continue
        i = item["image_id"] - 1
        for gid, ignore in zip(item["gtIds"], item["gtIgnore"]):
            if not ignore:
                people.append((i, gid))
        for score, gid, ignore in zip(
            item["dtScores"], item["dtMatches"][0], item["dtIgnore"][0]
        ):
            if not ignore:
                ranked.append((i, score, int(gid)))
    if tune:
        if not people:
            raise ValueError("Threshold tuning requires positive validation labels")
        grid = []
        for t in range(5, 100, 5):
            keep = [g for _, s, g in ranked if s >= t / 100]
            tp = sum(g > 0 for g in keep)
            grid.append(
                dict(threshold=t / 100, **ratios(tp, len(keep) - tp, len(people) - tp))
            )
        threshold = max(grid, key=lambda r: (r["F1"], r["threshold"]))["threshold"]
    hits = {g for _, s, g in ranked if s >= threshold and g}
    fp = Counter(i for i, s, g in ranked if s >= threshold and not g)
    groups = defaultdict(lambda: [0, 0, 0])
    sizes = defaultdict(lambda: [0, 0])
    for i in labels:
        groups["lighting/" + str(frames[i]["lighting_condition"])][1] += fp[i]
        for tag in ("occlusion", "distance"):
            if tag in frames[i]:
                groups[tag + "/" + str(frames[i][tag])][1] += fp[i]
    for i, g in people:
        a = truth[g - 1]
        for tag in ("lighting_condition", "occlusion", "distance"):
            if tag in frames[i]:
                key = tag.replace("_condition", "") + "/" + str(frames[i][tag])
                groups[key][0 if g in hits else 2] += 1
        rel = a["bbox"][3] / frames[i]["height"]
        size = "small" if rel < 0.2 else "medium" if rel < 0.5 else "large"
        for tag, value in [
            ("height", size),
            ("distance", a["distance"]),
            ("occlusion", a["occlusion"]),
        ]:
            if value is not None:
                sizes[tag + "/" + str(value)][int(g not in hits)] += 1
    out = dict(
        threshold=threshold,
        labeled_frames=len(labels),
        excluded_frames=len(frames) - len(labels),
        **ratios(len(hits), sum(fp.values()), len(people) - len(hits)),
        mAP50=float(ev.stats[1]) if people else None,
        mAP50_95=float(ev.stats[0]) if people else None,
        frame_groups={k: ratios(*v) for k, v in groups.items()},
        object_groups={
            k: dict(TP=t, FN=f, recall=t / (t + f)) for k, (t, f) in sizes.items()
        },
    )
    if tune:
        out["validation_grid"] = grid
    return out
