"""Colour-based tracking of a single coloured object -> metre coordinates.

Everything that used to be hard-wired (red colour, pixel origin, scale, minimum frame count)
is now configurable. No learned detector is used.

Coordinates: x grows right, y grows UP (image rows are flipped), both in metres relative to
``origin`` (pixel position of the metre-frame origin) divided by ``px_per_m``. Time is
measured from the first frame in which the object is detected.
"""
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

RED_RANGES = (((0, 120, 80), (10, 255, 255)), ((170, 120, 80), (180, 255, 255)))  # HSV (OpenCV: H 0-180)
FALLBACK_FPS = 30.0


class TrackingError(ValueError):
    """Video unreadable, object not found, or tracking too incomplete. Subclasses ValueError."""


@dataclass
class TrackResult:
    data: np.ndarray                       # (n, 3): t [s], x [m], y [m]
    n_frames: int                          # frames read
    n_detected: int                        # frames with the object found
    fps: float
    frame_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    config: dict = field(default_factory=dict)
    pixels: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # (n, 2) centroid [px_x, px_y] in the full frame

    @property
    def detection_rate(self):
        return self.n_detected / max(self.n_frames, 1)


def _resolve_fps(cap, fps):
    if fps is not None:
        if not np.isfinite(fps) or fps <= 0:
            raise TrackingError(f"fps must be positive, got {fps}")
        return float(fps)
    f = cap.get(cv2.CAP_PROP_FPS)
    if not f or not np.isfinite(f) or f <= 0 or f > 1000:
        warnings.warn(f"Video reports invalid fps ({f}); falling back to {FALLBACK_FPS}", stacklevel=3)
        return FALLBACK_FPS
    return float(f)


def _mask(frame, hsv_ranges):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in hsv_ranges:
        m |= cv2.inRange(hsv, tuple(lo), tuple(hi))
    return m


def _centroid(mask, min_area):
    """Centroid of the largest connected blob with area >= min_area (robust to stray pixels)."""
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    j = int(np.argmax(areas))
    if areas[j] < min_area:
        return None
    return cents[j + 1]


def track_video(path, fps=None, px_per_m=40.0, origin=(40, 440), hsv_ranges=RED_RANGES,
                roi=None, min_area=5, min_frames=8, min_detection_rate=0.5, max_frames=None):
    """Track an object and return a :class:`TrackResult`.

    roi: optional (x, y, w, h) pixel rectangle; only this region is searched (coordinates are
         still relative to the full frame / ``origin``).
    min_detection_rate: fraction of frames that must contain the object, else TrackingError.
    """
    if not np.isfinite(px_per_m) or px_per_m <= 0:
        raise TrackingError(f"px_per_m must be a positive number, got {px_per_m}")
    if len(origin) != 2 or not all(np.isfinite(origin)):
        raise TrackingError(f"origin must be a finite (x_px, y_px) pair, got {origin}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise TrackingError(f"Cannot open video: {path}")
    fps = _resolve_fps(cap, fps)
    rows, idx, pix, i = [], [], [], 0
    try:
        while max_frames is None or i < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            ox = oy = 0
            if roi is not None:
                x, y, w, h = (int(v) for v in roi)
                x, y = max(x, 0), max(y, 0)
                f = f[y:y + h, x:x + w]
                ox, oy = x, y
            c = _centroid(_mask(f, hsv_ranges), min_area) if f.size else None
            if c is not None:
                rows.append((i / fps, (c[0] + ox - origin[0]) / px_per_m, (origin[1] - (c[1] + oy)) / px_per_m))
                idx.append(i)
                pix.append((c[0] + ox, c[1] + oy))
            i += 1
    finally:
        cap.release()
    if i == 0:
        raise TrackingError(f"Video contains no readable frames: {path}")
    if len(rows) < min_frames:
        raise TrackingError(f"Object tracked in only {len(rows)} of {i} frames; need >= {min_frames}")
    if len(rows) / i < min_detection_rate:
        raise TrackingError(f"Object detected in only {len(rows)}/{i} frames "
                            f"(< min_detection_rate={min_detection_rate})")
    data = np.array(rows)
    data[:, 0] -= data[0, 0]                      # time starts at first detection
    cfg = dict(px_per_m=px_per_m, origin=tuple(origin), roi=roi, min_area=min_area,
               hsv_ranges=[list(map(list, r)) for r in hsv_ranges])
    return TrackResult(data, i, len(rows), fps, np.array(idx), cfg, np.array(pix))


def track(path, fps=None, px_per_m=40.0, origin=(40, 440), **kw):
    """Backwards-compatible wrapper: returns the (n, 3) array [t, x, y]."""
    return track_video(path, fps=fps, px_per_m=px_per_m, origin=origin, **kw).data


# ----------------------------------------------------------------------------- video inspection helpers
def video_info(path):
    """Basic facts about a video (frame count may be approximate for some codecs)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise TrackingError(f"Cannot open video: {path}")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    fps_ok = bool(fps and np.isfinite(fps) and 0 < fps <= 1000)
    fps = float(fps) if fps_ok else FALLBACK_FPS
    return dict(n_frames=n, fps=fps, fps_reported=fps_ok, width=w, height=h, duration=n / fps if n else 0.0)


def read_frame(path, index=0):
    """Return frame ``index`` as an RGB uint8 array (BGR->RGB for display)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise TrackingError(f"Cannot open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(index), 0))
        ok, f = cap.read()
    finally:
        cap.release()
    if not ok:
        raise TrackingError(f"Cannot read frame {index} of {path}")
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- colour selection
PRESET_COLOURS = {
    "red": RED_RANGES,
    "orange": (((8, 120, 100), (22, 255, 255)),),
    "yellow": (((22, 100, 100), (35, 255, 255)),),
    "green": (((38, 80, 60), (85, 255, 255)),),
    "blue": (((95, 100, 60), (130, 255, 255)),),
    "magenta": (((135, 80, 60), (168, 255, 255)),),
}


def hsv_ranges_from_sample(frame_rgb, point, radius=4, h_tol=10, s_tol=70, v_tol=70):
    """HSV range(s) around the colour sampled near pixel ``point`` = (x, y) of an RGB frame.

    Hue wraps at 180 in OpenCV, so a hue near 0/180 yields two ranges. Returns (ranges, mean_hsv).
    """
    h, w = frame_rgb.shape[:2]
    x, y = int(round(point[0])), int(round(point[1]))
    if not (0 <= x < w and 0 <= y < h):
        raise TrackingError(f"Sample point {(x, y)} is outside the {w}x{h} frame")
    patch = frame_rgb[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
    hh = hsv[:, 0]
    ang = hh / 180.0 * 2 * np.pi                                  # circular mean of hue
    hm = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)) / (2 * np.pi) * 180.0
    sm, vm = float(hsv[:, 1].mean()), float(hsv[:, 2].mean())
    if sm < 40 or vm < 40:      # dark pixels have unreliable (inflated) saturation in 8-bit HSV, so check V too
        raise TrackingError("Sampled pixel is grey/white/black or too dark: colour tracking needs a saturated, "
                            "reasonably bright object colour. Pick a point on the coloured object.")
    slo, shi = int(max(sm - s_tol, 30)), 255
    vlo, vhi = int(max(vm - v_tol, 30)), 255
    lo, hi = hm - h_tol, hm + h_tol
    if lo < 0:
        ranges = ((0, slo, vlo), (int(hi), shi, vhi)), ((int(180 + lo), slo, vlo), (180, shi, vhi))
    elif hi > 180:
        ranges = ((int(lo), slo, vlo), (180, shi, vhi)), ((0, slo, vlo), (int(hi - 180), shi, vhi))
    else:
        ranges = (((int(lo), slo, vlo), (int(hi), shi, vhi)),)
    return tuple(ranges), (float(hm), sm, vm)


def mask_preview(frame_rgb, hsv_ranges, roi=None):
    """Binary mask (uint8 0/255) the tracker would see on this frame (ROI applied)."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    m = _mask(bgr, hsv_ranges)
    if roi is not None:
        x, y, w, h = (int(v) for v in roi)
        keep = np.zeros_like(m)
        keep[max(y, 0):y + h, max(x, 0):x + w] = 255
        m &= keep
    return m


def px_per_m_from_reference(p1, p2, length_m):
    """Scale from two pixel points a known real distance apart."""
    d = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if d <= 0 or not length_m or length_m <= 0:
        raise TrackingError("Reference points must differ and the real length must be positive")
    return d / float(length_m)


# ----------------------------------------------------------------------------- kinematics
def kinematics(data, smooth_window=0, polyorder=3):
    """t, x, y -> DataFrame with velocity and acceleration (central differences).

    ``smooth_window`` (odd int >= polyorder+2, 0 = off) applies a Savitzky-Golay filter to the
    positions first. Numerical differentiation amplifies noise (acceleration most of all); with
    smoothing the derivatives are biased towards the filter's local polynomial, so the discovery
    stage always uses the raw positions, never these derived columns.
    Tracking gaps are treated as ordinary samples; spacing uses the real timestamps.
    """
    import pandas as pd
    from scipy.signal import savgol_filter
    d = np.asarray(data, float)
    if d.ndim != 2 or d.shape[1] != 3 or len(d) < 3:
        raise ValueError("kinematics needs an (n>=3, 3) array of [t, x, y]")
    t, x, y = d[:, 0], d[:, 1], d[:, 2]
    if np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    if smooth_window:
        w = int(smooth_window) | 1
        w = min(w, len(t) if len(t) % 2 else len(t) - 1)
        if w >= polyorder + 2:
            x, y = savgol_filter(x, w, polyorder), savgol_filter(y, w, polyorder)
    vx, vy = np.gradient(x, t), np.gradient(y, t)
    ax, ay = np.gradient(vx, t), np.gradient(vy, t)
    return pd.DataFrame(dict(t=t, x=x, y=y, vx=vx, vy=vy, ax=ax, ay=ay, speed=np.hypot(vx, vy)))
