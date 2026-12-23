"""One process per model so allocator and RSS histories are independent."""

import hashlib
import json
import platform
import sys
import threading
import time
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np
import psutil
import torch
from detectors import MODELS


def read(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    return img


def benchmark(folder, name):
    cfg = json.loads((folder / "run.json").read_text())
    frames = cfg["frames"]
    device = torch.device(cfg["device"])
    torch.manual_seed(42)
    torch.set_num_threads(cfg["threads"])
    cv2.setNumThreads(1)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)

    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    detector = MODELS[name](str(device))
    params = sum(p.numel() for p in detector.model.parameters())
    first = read(frames[0]["path"])
    for _ in range(cfg["warmup"]):
        detector(first)
    sync()
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    proc = psutil.Process()
    peak = proc.memory_info().rss
    stop = threading.Event()

    def monitor():
        nonlocal peak
        while not stop.wait(0.01):
            peak = max(peak, proc.memory_info().rss)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    timings, results = [], []
    for rep in range(cfg["repeats"]):
        row = []
        for f in frames:
            img = read(f["path"])
            sync()
            start = time.perf_counter()
            boxes = detector(img)
            sync()
            row.append(1000 * (time.perf_counter() - start))
            if rep == 0:
                h, w = img.shape[:2]
                valid = []
                for x, y, r, b, score in boxes:
                    x, y, r, b = max(0, x), max(0, y), min(w, r), min(h, b)
                    if r > x and b > y:
                        valid.append(
                            {
                                "class": "person",
                                "bbox": [x, y, r, b],
                                "confidence": score,
                            }
                        )
                results.append(sorted(valid, key=lambda a: -a["confidence"]))
        timings.append(row)
        print(name, rep + 1, "mean ms", round(np.mean(row), 2), flush=True)
    stop.set()
    thread.join()
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                s.split(":")[-1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    info = dict(
        model=name,
        device=str(device),
        cpu=cpu,
        os=platform.platform(),
        gpu=torch.cuda.get_device_name(device) if gpu else None,
        ram_MiB=psutil.virtual_memory().total / 2**20,
        peak_RSS_MiB=peak / 2**20,
        peak_cuda_MiB=torch.cuda.max_memory_allocated(device) / 2**20 if gpu else None,
        python=platform.python_version(),
        torch=torch.__version__,
        opencv=cv2.__version__,
        ultralytics=version("ultralytics"),
        input_size=[640, 640],
        parameters=params,
        checkpoint_MiB=detector.weights.stat().st_size / 2**20,
        sha256=hashlib.sha256(detector.weights.read_bytes()).hexdigest(),
        latency_ms=float(np.mean(timings)),
        p95_ms=float(np.percentile(timings, 95)),
        fps=1000 / float(np.mean(timings)),
        repeat_ms=np.mean(timings, axis=1).tolist(),
        warmup=cfg["warmup"],
        repeats=cfg["repeats"],
        threads=cfg["threads"],
    )
    out = folder / name
    out.mkdir(exist_ok=True)
    for key, data in [
        ("performance", info),
        ("candidates", results),
        ("timings_ms", timings),
    ]:
        (out / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    with torch.no_grad():
        benchmark(Path(sys.argv[1]), sys.argv[2])
