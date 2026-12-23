import csv
import re
import time
from argparse import Namespace
from pathlib import Path
import cv2
import extract_frames as supplied

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".ppm"}
VIDEOS = {
    ".mp4",
    ".m4v",
    ".avi",
    ".mkv",
    ".webm",
    ".mov",
    ".mpg",
    ".mpeg",
    ".ts",
    ".wmv",
}


def prepare(source, folder, options):
    start = time.perf_counter()
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir() and folder.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep the run folder outside the dataset")
    paths = sorted(source.rglob("*")) if source.is_dir() else [source]
    frames = []
    for path in paths:
        if not path.is_file():
            continue
        key = path.relative_to(source).as_posix() if source.is_dir() else path.name
        suffix = path.suffix.lower()
        if suffix in IMAGES:
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"Bad image: {path}")
            h, w = img.shape[:2]
            tag = re.fullmatch(r"frame_\d+_f(\d+)_t(\d+\.\d+)s(?:_\d+)?", path.stem)
            frames.append(
                dict(
                    path=str(path.resolve()),
                    file_name=key,
                    width=w,
                    height=h,
                    frame_id=int(tag[1]) if tag else len(frames),
                    timestamp=float(tag[2]) if tag else None,
                    video=None,
                    lighting_condition=supplied.analyze_lighting(img)[0],
                )
            )
        elif suffix in VIDEOS:
            dest = folder / "frames" / key
            if not supplied.extract_frames(
                Namespace(input=path, output=dest, **options)
            ):
                raise ValueError(f"No extracted frames for {path}")
            with (dest / "images_metadata.csv").open(
                encoding="utf-8-sig", newline=""
            ) as fp:
                for row in csv.DictReader(fp):
                    w, h = map(int, row["resolution"].split("x"))
                    frames.append(
                        dict(
                            path=str((dest / row["file_name"]).resolve()),
                            file_name=key + "/" + row["file_name"],
                            width=w,
                            height=h,
                            frame_id=int(row["frame_number"]),
                            timestamp=float(row["timestamp_sec"]),
                            video=key,
                            lighting_condition=row["lighting_condition"],
                        )
                    )
    if not frames:
        raise ValueError("No supported images or videos")
    return frames, time.perf_counter() - start


def render(folder, frames, preds, times, threshold, fps):
    writer = None
    current = None
    records = []
    try:
        for i, (frame, candidates) in enumerate(zip(frames, preds, strict=True)):
            img = cv2.imread(frame["path"])
            boxes = [p for p in candidates if p["confidence"] >= threshold]
            ms = sum(rep[i] for rep in times) / len(times)
            record = {k: v for k, v in frame.items() if k != "path"}
            records.append(dict(**record, latency_ms=ms, detections=boxes))
            h, w = img.shape[:2]
            scale = min(1.0, max(0.32, w / 2000))
            thick = max(1, round(scale * 2))

            def caption(text, x, y, bg):
                (tw, th), base = cv2.getTextSize(text, 0, scale, thick)
                x, y = max(0, min(w - tw - 6, x)), max(th + 4, min(h - base - 2, y))
                cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + base + 2), bg, -1)
                cv2.putText(
                    img, text, (x + 3, y), 0, scale, (255, 255, 255), thick, cv2.LINE_AA
                )

            # Compact confidence tags leave more of a crowded scene visible.
            occupied = []
            for box in reversed(boxes):
                x, y, r, b = map(round, box["bbox"])
                cv2.rectangle(img, (x, y), (r, b), (70, 250, 146), thick)
            for box in boxes:
                x, y, r, b = map(round, box["bbox"])
                label = f"{box['confidence']:.2f}"
                (tw, th), base = cv2.getTextSize(label, 0, scale, thick)
                step = th + base + 7
                left = max(0, min(w - tw - 6, (x + r - tw - 6) // 2))
                for dy in (-6, step - 6, 2 * step - 6, -step - 6):
                    top = y + dy - th - 4
                    if (
                        top < 0
                        or top + step > h
                        or any(
                            abs(top - v) < step and abs(left - u) < tw + 7
                            for u, v in occupied
                        )
                    ):
                        continue
                    break
                else:
                    top = max(0, y - step)
                occupied.append((left, top))
                caption(label, left, top + th + 4, (45, 92, 10))
            caption(
                f"{folder.name}  #{frame['frame_id']}  {ms:.1f} ms  person x {len(boxes)}",
                0,
                h - 10,
                (48, 30, 20),
            )
            dest = folder / "images" / (frame["file_name"] + ".jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dest), img):
                raise OSError(dest)
            if frame["video"]:
                if current != frame["video"]:
                    if writer is not None:
                        writer.release()
                    current = frame["video"]
                    video = folder / "videos" / (current + ".mp4")
                    video.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(video),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (w + w % 2, h + h % 2),
                    )
                    if not writer.isOpened():
                        raise OSError(video)
                writer.write(
                    cv2.copyMakeBorder(img, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
                )
    finally:
        if writer is not None:
            writer.release()
    return records
