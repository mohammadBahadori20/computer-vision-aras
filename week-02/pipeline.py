"""Week 2 entry point. Run from any working directory."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from media import prepare, render


NAMES = ["yolo26s", "rtdetrv4-s"]

WEIGHTS = {"yolo26s": "yolo26s.pt", "rtdetrv4-s": "rt.pth"}


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def finish(folder, cfg, thresholds, score=None):
    frames = cfg["frames"]
    results = {}
    for model in cfg["models"]:
        dest = folder / model
        preds = json.loads(read(dest / "candidates.json"))
        times = json.loads(read(dest / "timings_ms.json"))
        perf = json.loads(read(dest / "performance.json"))
        threshold = thresholds[model]
        if score is not None:
            metrics = score(preds, threshold)
            save(dest / "accuracy.json", metrics)
            perf.update(metrics)
            threshold = thresholds[model] = metrics["threshold"]
        perf["threshold"] = threshold
        start = time.perf_counter()
        records = render(dest, frames, preds, times, threshold, cfg["playback_fps"])
        perf["render_seconds"] = time.perf_counter() - start
        save(dest / "detections.json", records)
        results[model] = perf
    save(folder / "thresholds.json", thresholds)
    save(folder / "summary.json", results)
    return results


def parser(description, benchmark=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("source", type=Path)
    p.add_argument("--out", required=True, type=Path)

    p.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    group = p.add_mutually_exclusive_group()
    if benchmark:
        group.add_argument(
            "--tune", action="store_true", help="Use on a validation split only"
        )
    group.add_argument(
        "--thresholds", type=Path, help="Frozen validation thresholds.json"
    )
    group.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=5 if benchmark else 0)
    p.add_argument("--repeats", type=int, default=3 if benchmark else 1)
    p.add_argument("--extraction", type=Path, default=ROOT / "configs/extraction.json")
    return p


def execute(p, a, scorer_factory=None):
    if (
        min(a.threads, a.repeats) < 1
        or a.warmup < 0
        or len(a.models) != len(set(a.models))
    ):
        p.error(
            "Use positive threads and repeats, nonnegative warmup and unique models"
        )
    opts = json.loads(read(a.extraction))
    if (opts["fps"] is None) == (opts["interval"] is None):
        p.error("Set exactly one of fps and interval")
    rate = opts["fps"] if opts["fps"] is not None else opts["interval"]
    if (
        rate <= 0
        or opts["start"] < 0
        or (opts["end"] is not None and opts["end"] <= opts["start"])
    ):
        p.error("Invalid sample rate or time range")
    if opts["format"] not in ("jpg", "png", "jpeg", "webp", "bmp") or opts["dedup"] < 0:
        p.error("Invalid extraction settings")
    thresholds = (
        json.loads(read(a.thresholds))
        if a.thresholds
        else {n: a.conf for n in a.models}
    )
    if not all(0.001 <= thresholds.get(n, -1) <= 1 for n in a.models):
        p.error("Provide one threshold in [0.001,1] per model")
    if a.out.exists():
        p.error("Choose a new --out directory to preserve previous runs")
    for n in a.models:
        if not (
            ROOT / "models" / WEIGHTS[n]
        ).is_file():
            p.error("Run python setup_models.py first")
    frames, seconds = prepare(a.source, a.out, opts)
    a.out.mkdir(parents=True, exist_ok=True)
    score = scorer_factory(frames) if scorer_factory else None
    cfg = dict(
        frames=frames,
        device=a.device,
        threads=a.threads,
        warmup=a.warmup,
        repeats=a.repeats,
        models=a.models,
        extraction=opts,
        prepare_seconds=seconds,
        playback_fps=opts["fps"] or 1 / opts["interval"],
        tune=getattr(a, "tune", False),
        ground_truth=str(a.gt.resolve()) if scorer_factory else None,
    )
    save(a.out / "run.json", cfg)
    for name in a.models:
        subprocess.run(
            [sys.executable, str(ROOT / "src/worker.py"), str(a.out), name], check=True
        )
    results = finish(a.out, cfg, thresholds, score)
    print(a.out / "summary.json")
    return results