#!/usr/bin/env python3
"""Download a small, real-world sample from the Morpheus physics video dataset.

Downloads four free-fall and four projectile-motion videos (30 FPS) into data/real_world.
The clips are kept separate from the synthetic baseline. Requires internet access.
"""
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "real_world"
BASE = "https://huggingface.co/datasets/physics-from-video/morpheus-real-world/resolve/main"

CLIPS = [
    ("free_fall", "video_0_fps30", "real-world-cropped/falling_ball/video_0_fps30/cropped_video.mp4"),
    ("free_fall", "video_2_fps30", "real-world-cropped/falling_ball/video_2_fps30/cropped_video.mp4"),
    ("free_fall", "video_3_fps30", "real-world-cropped/falling_ball/video_3_fps30/cropped_video.mp4"),
    ("free_fall", "video_4_fps30", "real-world-cropped/falling_ball/video_4_fps30/cropped_video.mp4"),
    ("projectile", "video_5_fps30_cropped", "real-world-cropped/projectile/video_5_fps30_cropped/cropped_video.mp4"),
    ("projectile", "video_6_fps30_cropped", "real-world-cropped/projectile/video_6_fps30_cropped/cropped_video.mp4"),
    ("projectile", "video_7_fps30_cropped", "real-world-cropped/projectile/video_7_fps30_cropped/cropped_video.mp4"),
    ("projectile", "video_8_fps30_cropped", "real-world-cropped/projectile/video_8_fps30_cropped/cropped_video.mp4"),
]

def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already present: {destination.relative_to(ROOT)}")
        return
    request = Request(url, headers={"User-Agent": "FromPixelsToPrinciples/1.0"})
    tmp = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=90) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if not tmp.exists() or tmp.stat().st_size < 10_000:
            raise RuntimeError("Downloaded file is unexpectedly small; check the dataset URL.")
        tmp.replace(destination)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        print(f"Downloaded: {destination.relative_to(ROOT)} ({destination.stat().st_size/1024:.1f} KB)")
        return digest
    finally:
        tmp.unlink(missing_ok=True)

def main():
    manifest = []
    for kind, name, relative_url in CLIPS:
        destination = OUT / kind / f"{name}.mp4"
        digest = download(f"{BASE}/{relative_url}", destination)
        manifest.append({
            "name": name, "kind": kind, "source": "real-world",
            "fps": 30, "video": str(destination.relative_to(ROOT)),
            "dataset": "Morpheus Real-World Physics Videos",
            "dataset_url": "https://huggingface.co/datasets/physics-from-video/morpheus-real-world",
            "license": "MIT", "sha256": digest,
            "calibration": "Not supplied; calibrate from a known reference in Experiment Lab."
        })
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nFinished. Open Streamlit → Experiment Lab → downloaded real-world sample.")
    print("IMPORTANT: select the object colour and calibrate each clip yourself before tracking.")
    print("These clips are not pre-tracked coordinate data and do not include metric calibration.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Dataset download failed: {exc}", file=sys.stderr)
        raise
