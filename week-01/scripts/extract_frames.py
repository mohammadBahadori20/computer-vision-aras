#!/usr/bin/env python3

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

CSV_COLUMNS = [
    "saved_index",
    "file_name",
    "video_source",
    "extraction_time",
    "frame_number",
    "timestamp_sec",
    "timestamp_hms",
    "resolution",
    "lighting_condition",
    "brightness_mean",
    "notes",
]


def format_timestamp(seconds: float) -> str:
    """Seconds -> HH:MM:SS.mmm"""
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def resize_frame(frame, width, height):
    """Resize to (width, height). If only one is given, keep aspect ratio."""
    if not width and not height:
        return frame
    h, w = frame.shape[:2]
    if width and height:
        new_w, new_h = width, height
    elif width:
        new_w, new_h = width, max(1, round(h * width / w))
    else:
        new_w, new_h = max(1, round(w * height / h)), height
    interp = cv2.INTER_AREA if (new_w * new_h) < (w * h) else cv2.INTER_LINEAR
    return cv2.resize(frame, (new_w, new_h), interpolation=interp)


def signature(frame, size=(64, 64)):
    """Small grayscale blurred thumbnail used for cheap similarity comparison."""
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)


def is_duplicate(sig, last_sig, threshold):
    """True if mean absolute difference (0-255 scale) is below threshold."""
    if last_sig is None:
        return False
    return float(np.mean(np.abs(sig - last_sig))) < threshold


def analyze_lighting(frame):
    """Return (label, mean_brightness, notes_list)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    std = float(gray.std())
    dark_ratio = float((gray < 40).mean())
    bright_ratio = float((gray > 215).mean())

    if mean < 60:
        label = "dark"
    elif mean < 100:
        label = "dim"
    elif mean <= 180:
        label = "normal"
    else:
        label = "bright"

    notes = []
    if std < 25:
        notes.append("low contrast")
    if bright_ratio > 0.25:
        notes.append("overexposed areas")
    if dark_ratio > 0.50:
        notes.append("underexposed areas")
    return label, mean, notes


def sharpness_note(frame, threshold=60.0):
    """Flag blurry frames using variance of the Laplacian."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return "blurry" if score < threshold else None


def analyze_frame(frame):
    """Run all analyses on the ORIGINAL (un-resized) frame."""
    lighting, brightness, notes = analyze_lighting(frame)
    blur = sharpness_note(frame)
    if blur:
        notes.append(blur)
    return {
        "lighting": lighting,
        "brightness": round(brightness, 1),
        "auto_notes": notes,
    }

def extract_frames(args) -> int:
    video_path = Path(args.input)
    if not video_path.is_file():
        sys.exit(f"Error: video file not found: {video_path}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Error: cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 0 or np.isnan(video_fps):
        video_fps = 25.0
        print("Warning: could not read video FPS, assuming 25.", file=sys.stderr)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    interval = args.interval if args.interval is not None else 1.0 / args.fps
    step = max(1.0, interval * video_fps)  # frames between samples (float, avoids drift)

    start_frame = int(args.start * video_fps) if args.start else 0
    end_frame = int(args.end * video_fps) if args.end else None
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    ext = args.format.lower()
    if ext in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    elif ext == "webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, args.quality]
    else:
        params = []

    source = str(video_path.resolve())

    print(f"Video: {video_path.name} | {video_fps:.2f} fps | {total_frames} frames "
          f"| sampling every {interval:.3f}s (~{step:.1f} frames)")

    csv_path = out_dir / "images_metadata.csv"
    saved = skipped_dup = 0
    last_sig = None
    frame_idx = start_frame
    k = 0                     
    next_idx = start_frame    

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)

        while True:
            if end_frame is not None and frame_idx > end_frame:
                break

            if frame_idx < next_idx:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break

            k += 1
            next_idx = start_frame + int(round(k * step))
            ts = frame_idx / video_fps

            if not args.no_dedup:
                sig = signature(frame)
                if is_duplicate(sig, last_sig, args.dedup):
                    skipped_dup += 1
                    frame_idx += 1
                    continue
                last_sig = sig

            info = analyze_frame(frame)

            out_frame = resize_frame(frame, args.width, args.height)
            name = f"frame_{saved:06d}_f{frame_idx:07d}_t{ts:010.3f}s.{ext}"
            if not cv2.imwrite(str(out_dir / name), out_frame, params):
                print(f"Warning: failed to write {name}", file=sys.stderr)
                frame_idx += 1
                continue

            notes = list(info["auto_notes"])
            if args.notes:
                notes.append(args.notes)

            oh, ow = out_frame.shape[:2]
            writer.writerow([
                saved,
                name,
                source,
                datetime.now().astimezone().isoformat(timespec="seconds"),
                frame_idx,
                f"{ts:.3f}",
                format_timestamp(ts),
                f"{ow}x{oh}",
                info["lighting"],
                info["brightness"],
                "; ".join(notes),
            ])
            saved += 1
            frame_idx += 1

            if total_frames and saved % 50 == 0:
                print(f"  ... {saved} saved ({frame_idx / total_frames:.0%})")

    cap.release()
    print(f"Done. Saved {saved} frame(s), skipped {skipped_dup} near-duplicate(s).")
    print(f"Images + metadata: {out_dir.resolve()}  (log: {csv_path.name})")
    return saved


def parse_args():
    p = argparse.ArgumentParser(description="Extract frames from a video with OpenCV.")
    p.add_argument("-i", "--input", required=True, help="Path to the video file")
    p.add_argument("-o", "--output", required=True, help="Directory to save frames")

    rate = p.add_mutually_exclusive_group()
    rate.add_argument("--interval", type=float,
                      help="Seconds between extracted frames (e.g. 2 = one frame every 2s)")
    rate.add_argument("--fps", type=float,
                      help="Extraction rate in frames per second (e.g. 5 = five frames/s)")

    p.add_argument("--start", type=float, default=0, help="Start time in seconds (default 0)")
    p.add_argument("--end", type=float, default=None, help="End time in seconds (default: end of video)")

    p.add_argument("--width", type=int, help="Output width in px (keeps aspect ratio if height omitted)")
    p.add_argument("--height", type=int, help="Output height in px (keeps aspect ratio if width omitted)")

    p.add_argument("--dedup", type=float, default=2.0,
                   help="Near-duplicate threshold: mean abs pixel diff (0-255) below which a frame "
                        "is skipped. Higher = more aggressive (default 2.0)")
    p.add_argument("--no-dedup", action="store_true", help="Disable near-duplicate filtering")

    p.add_argument("--notes", default="",
                   help="Free-text note appended to every image's 'notes' field")

    p.add_argument("--format", default="jpg", choices=["jpg", "jpeg", "png", "webp", "bmp"],
                   help="Image format (default jpg)")
    p.add_argument("--quality", type=int, default=95, help="JPEG/WebP quality 1-100 (default 95)")

    args = p.parse_args()

    if args.interval is None and args.fps is None:
        args.interval = 1.0  # default: one frame per second
    if args.interval is not None and args.interval <= 0:
        p.error("--interval must be > 0")
    if args.fps is not None and args.fps <= 0:
        p.error("--fps must be > 0")
    if (args.width is not None and args.width <= 0) or (args.height is not None and args.height <= 0):
        p.error("--width/--height must be > 0")
    if args.dedup < 0:
        p.error("--dedup must be >= 0")
    return args


if __name__ == "__main__":
    extract_frames(parse_args())
