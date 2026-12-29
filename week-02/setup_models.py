"""Install the exact source snapshot and weights used by the pilot."""

from pathlib import Path
import hashlib
import shutil
import zipfile
import requests

ROOT = Path(__file__).resolve().parent / "models"
ROOT.mkdir(exist_ok=True)
revision = "55fefaaed7efe2a5f72d0a18fd4e05965e35c292"


def fetch(name, url, expected=None):
    target = ROOT / name

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    if target.exists():
        if expected is not None and digest(target) != expected:
            raise ValueError(f"Different file at {target}. Move it aside first.")
        return target
    print("Downloading", name, flush=True)
    part = ROOT / (name + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with part.open("wb") as stream:
            for chunk in r.iter_content(1024**2):
                stream.write(chunk)
    if expected is not None and digest(part) != expected:
        part.unlink()
        raise ValueError(
            f"Unexpected download for {name}. See README for manual installation."
        )
    part.rename(target)
    return target


if __name__ == "__main__":
    if not (ROOT / "RT-DETRv4").exists():
        path = fetch(
            "source.zip",
            f"https://codeload.github.com/RT-DETRs/RT-DETRv4/zip/{revision}",
            "aa898d05a3e26a6b390b24a49502ad43ee38cd1eec1a8818793d30196d389eae",
        )
        with zipfile.ZipFile(path) as archive:
            archive.extractall(ROOT)
        shutil.move(ROOT / ("RT-DETRv4-" + revision), ROOT / "RT-DETRv4")
    fetch(
        "yolo26s.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
        # Ultralytics publishes the asset, but does not provide a stable
        # checksum in the release metadata. The file is still downloaded
        # atomically and reused on subsequent runs.
    )
    fetch(
        "rt.pth",
        "https://drive.usercontent.google.com/download?id=1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z&export=download&confirm=t",
        "238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee",
    )
    print("Model files ready")