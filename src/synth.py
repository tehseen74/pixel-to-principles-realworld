"""Synthetic experiment videos (free fall + projectile).

Ground truth is written ONLY to a metadata file used by the evaluator. A separate,
ground-truth-free ``manifest.json`` (video paths + calibration) is what training code may use.

Output layout (never touches anything outside the directories derived from ``out``):

* ``out == <root>/synthetic``  (the project layout) ->
      videos:    <root>/synthetic/exp_XX_kind.mp4
      metadata:  <root>/metadata/ground_truth_EVALUATION_ONLY.json
      manifest:  <root>/metadata/manifest.json
* any other ``out`` (tests, scratch dirs) -> metadata and manifest are written INSIDE ``out``.

Pass ``metadata_path=...`` to override the ground-truth location explicitly.
Paths inside the JSON files are stored relative to the JSON file, so they stay valid when the
project is moved; use :func:`load_metadata` to get absolute, directly usable paths back.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

from . import video

G = 9.81
PX_PER_M = 40.0
FPS = 30
W, H = 640, 480
ORIGIN_PX = (40, H - 40)            # pixel position of metre-coordinate (0, 0)
GT_NAME = "ground_truth_EVALUATION_ONLY.json"
MANIFEST_NAME = "manifest.json"
DEFAULT_NOISE_LEVELS = (0.0, 0.5, 1.0)


def render(xs, ys, path, noise_px, rng):
    """Render a red ball at metre positions (xs, ys) into an mp4 at ``path``.

    OpenCV can only write MPEG-4 Part 2 (``mp4v``), which browsers cannot play, so the file is
    written to a temporary name and then transcoded to H.264 (see ``src.video``). If ffmpeg is
    unavailable the mp4v file is kept (tracking still works; browser playback does not).
    """
    path = Path(path)
    raw = path.with_name(path.stem + ".raw_mp4v.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {raw}")
    for x, y in zip(xs, ys):
        f = np.full((H, W, 3), 30, np.uint8)
        cx = x * PX_PER_M + ORIGIN_PX[0] + rng.normal(0, noise_px)
        cy = ORIGIN_PX[1] - y * PX_PER_M + rng.normal(0, noise_px)
        cv2.circle(f, (int(round(cx)), int(round(cy))), 8, (0, 0, 255), -1)
        vw.write(f)
    vw.release()
    try:
        video.transcode_h264(raw, path)
        raw.unlink(missing_ok=True)
    except video.VideoError:
        raw.replace(path)


def _paths(out, metadata_path):
    out = Path(out)
    if metadata_path is not None:
        gt = Path(metadata_path)
    elif out.name == "synthetic":
        gt = out.parent / "metadata" / GT_NAME
    else:
        gt = out / GT_NAME
    return out, gt, gt.parent / MANIFEST_NAME


def _rel(target, start_dir):
    return Path(os.path.relpath(Path(target).resolve(), Path(start_dir).resolve())).as_posix()


def generate(out="data/synthetic", n=12, seed=0, metadata_path=None, noise_levels=DEFAULT_NOISE_LEVELS):
    """Generate ``n`` experiments (first half free fall, second half projectile).

    Returns a list of ground-truth dicts whose ``video`` entry is a usable path
    (``out / filename``). Deterministic for a given (n, seed, noise_levels).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(noise_levels) == 0 or min(noise_levels) < 0:
        raise ValueError("noise_levels must be a non-empty sequence of values >= 0")
    rng = np.random.default_rng(seed)
    out, gt_path, man_path = _paths(out, metadata_path)
    out.mkdir(parents=True, exist_ok=True)
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(n):
        kind = "free_fall" if i < n // 2 else "projectile"
        y0 = rng.uniform(3, 8)
        T = 1.0
        if kind == "free_fall":
            vx = 0.0
            vy = rng.uniform(-1, 3)
            x0 = rng.uniform(1, 8)
        else:
            sp = rng.uniform(5, 9)
            ang = np.radians(rng.uniform(25, 65))
            y0 = rng.uniform(0.5, 2)
            vx, vy = sp * np.cos(ang), sp * np.sin(ang)
            x0 = rng.uniform(0.5, 2)
            T = 1.1
        t = np.arange(0, T, 1 / FPS)
        xs = x0 + vx * t
        ys = y0 + vy * t - 0.5 * G * t ** 2
        keep = (ys > 0) & (xs * PX_PER_M < W - 60)
        t, xs, ys = t[keep], xs[keep], ys[keep]
        noise = float(rng.choice(list(noise_levels)))
        p = out / f"exp_{i:02d}_{kind}.mp4"
        render(xs, ys, p, noise, rng)
        meta.append(dict(id=f"exp_{i:02d}", kind=kind, video=str(p), x0=float(x0), y0=float(y0),
                         vx=float(vx), vy=float(vy), g=G, noise_px=noise, n_frames=int(len(t))))
    gt_dir = gt_path.parent
    disk = [dict(m, video=_rel(m["video"], gt_dir)) for m in meta]
    with open(gt_path, "w") as fh:
        json.dump(disk, fh, indent=1)
    manifest = [dict(id=m["id"], video=_rel(m["video"], gt_dir), fps=FPS, px_per_m=PX_PER_M,
                     origin_px=list(ORIGIN_PX)) for m in meta]          # NO physics / ground truth here
    with open(man_path, "w") as fh:
        json.dump(manifest, fh, indent=1)
    return meta


def load_metadata(path):
    """Load a ground-truth or manifest JSON; ``video`` paths are resolved to absolute paths."""
    path = Path(path)
    with open(path) as fh:
        meta = json.load(fh)
    for m in meta:
        v = Path(m["video"])
        m["video"] = str(v if v.is_absolute() else (path.parent / v).resolve())
    return meta
