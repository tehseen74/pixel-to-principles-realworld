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


def _clean_mask(mask, kernel_size=1):
    if kernel_size < 1 or (kernel_size > 1 and kernel_size % 2 == 0):
        raise TrackingError("morphology_kernel must be 1 or a positive odd number")
    if kernel_size <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)


def _components(mask, min_area):
    """Return plausible connected colour blobs without assuming circular objects."""
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for label in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area or w == 0 or h == 0:
            continue
        aspect = max(w / h, h / w)
        extent = area / (w * h)
        if aspect > 8.0 or extent < 0.035:
            continue
        candidates.append(dict(center=cents[label], area=area, extent=extent))
    return candidates


def _select_component(candidates, previous, prior, frame_index, max_link_distance, max_gap_frames):
    if not candidates:
        return None
    if previous is None:
        return max(candidates, key=lambda c: c["area"] * (0.75 + 0.25 * c["extent"]))

    center, area, last_index = previous
    gap = frame_index - last_index
    if gap - 1 > max_gap_frames:
        return None
    predicted = center
    if prior is not None:
        old_center, _, old_index = prior
        step = (center - old_center) / max(last_index - old_index, 1)
        predicted = center + step * gap
    gate = max_link_distance * gap
    eligible = []
    for candidate in candidates:
        distance = float(np.linalg.norm(candidate["center"] - predicted))
        if distance <= gate:
            size_change = abs(float(np.log(max(candidate["area"], 1) / max(area, 1))))
            score = distance / max(gate, 1.0) + 0.25 * size_change + 0.15 * (1.0 - candidate["extent"])
            eligible.append((score, candidate))
    return min(eligible, key=lambda item: item[0])[1] if eligible else None


def track_video(path, fps=None, px_per_m=40.0, origin=(40, 440), hsv_ranges=RED_RANGES,
                roi=None, min_area=5, min_frames=8, min_detection_rate=0.5, max_frames=None,
                morphology_kernel=1, max_link_distance=None, max_gap_frames=3):
    """Track an object and return a :class:`TrackResult`.

    roi: optional (x, y, w, h) pixel rectangle; only this region is searched (coordinates are
         still relative to the full frame / ``origin``).
    min_detection_rate: fraction of frames that must contain the object, else TrackingError.
    """
    if not np.isfinite(px_per_m) or px_per_m <= 0:
        raise TrackingError(f"px_per_m must be a positive number, got {px_per_m}")
    if len(origin) != 2 or not all(np.isfinite(origin)):
        raise TrackingError(f"origin must be a finite (x_px, y_px) pair, got {origin}")
    if min_area < 1:
        raise TrackingError(f"min_area must be at least 1, got {min_area}")
    if morphology_kernel < 1 or (morphology_kernel > 1 and morphology_kernel % 2 == 0):
        raise TrackingError("morphology_kernel must be 1 or a positive odd number")
    if max_link_distance is not None and (not np.isfinite(max_link_distance) or max_link_distance <= 0):
        raise TrackingError("max_link_distance must be positive when specified")
    if max_gap_frames < 0:
        raise TrackingError(f"max_gap_frames cannot be negative, got {max_gap_frames}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise TrackingError(f"Cannot open video: {path}")
    fps = _resolve_fps(cap, fps)
    idx, pix, i = [], [], 0
    previous = prior = None
    link_distance = float(max_link_distance) if max_link_distance is not None else None
    try:
        while max_frames is None or i < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            ox = oy = 0
            if roi is not None:
                x, y, w, h = (int(v) for v in roi)
                if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > f.shape[1] or y + h > f.shape[0]:
                    raise TrackingError(f"ROI {roi} is outside the {f.shape[1]}x{f.shape[0]} frame")
                f = f[y:y + h, x:x + w]
                ox, oy = x, y
            if link_distance is None:
                link_distance = max(float(np.hypot(f.shape[1], f.shape[0]) * 0.12), 12.0)
            candidates = _components(_clean_mask(_mask(f, hsv_ranges), morphology_kernel), min_area)
            for candidate in candidates:
                candidate["center"] = candidate["center"] + (ox, oy)
            selected = _select_component(candidates, previous, prior, i, link_distance, int(max_gap_frames))
            if selected is not None:
                c = selected["center"]
                idx.append(i)
                full_center = np.asarray(c, dtype=float)
                pix.append(full_center)
                prior = previous
                previous = (full_center, selected["area"], i)
            i += 1
    finally:
        cap.release()
    if i == 0:
        raise TrackingError(f"Video contains no readable frames: {path}")
    if len(idx) < min_frames:
        raise TrackingError(f"Object tracked in only {len(idx)} of {i} frames; need >= {min_frames}")
    if len(idx) / i < min_detection_rate:
        raise TrackingError(f"Object detected in only {len(idx)}/{i} frames "
                            f"(< min_detection_rate={min_detection_rate})")
    data = pixels_to_motion(np.asarray(pix), np.asarray(idx), fps, px_per_m, origin)
    cfg = dict(px_per_m=px_per_m, origin=tuple(origin), roi=roi, min_area=min_area,
               morphology_kernel=morphology_kernel, max_link_distance=link_distance,
               max_gap_frames=int(max_gap_frames),
               hsv_ranges=[list(map(list, r)) for r in hsv_ranges])
    return TrackResult(data, i, len(idx), fps, np.array(idx), cfg, np.array(pix))


def track(path, fps=None, px_per_m=40.0, origin=(40, 440), **kw):
    """Backwards-compatible wrapper: returns the (n, 3) array [t, x, y]."""
    return track_video(path, fps=fps, px_per_m=px_per_m, origin=origin, **kw).data


def pixels_to_motion(pixels, frame_indices, fps, px_per_m, origin):
    """Convert detected full-frame pixels to sparse [t, x, y] metre observations."""
    pixels = np.asarray(pixels, dtype=float)
    frame_indices = np.asarray(frame_indices, dtype=int)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) != len(frame_indices) or not len(pixels):
        raise TrackingError("pixels and frame_indices must describe the same non-empty set of detections")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(px_per_m) or px_per_m <= 0:
        raise TrackingError("fps and px_per_m must be positive finite values")
    if len(origin) != 2 or not np.all(np.isfinite(origin)):
        raise TrackingError(f"origin must be a finite (x_px, y_px) pair, got {origin}")
    times = (frame_indices - frame_indices[0]) / float(fps)
    x = (pixels[:, 0] - origin[0]) / float(px_per_m)
    y = (origin[1] - pixels[:, 1]) / float(px_per_m)
    return np.column_stack((times, x, y))


def image_point_to_frame(point, display_size, frame_shape):
    """Map a component's displayed-image coordinates to full-frame (x, y) pixels."""
    display_width, display_height = display_size
    frame_height, frame_width = frame_shape[:2]
    if display_width <= 0 or display_height <= 0 or frame_width <= 0 or frame_height <= 0:
        raise TrackingError("Displayed and frame dimensions must be positive")
    x = int(round(float(point[0]) * frame_width / display_width))
    y = int(round(float(point[1]) * frame_height / display_height))
    return min(max(x, 0), frame_width - 1), min(max(y, 0), frame_height - 1)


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


def hsv_ranges_from_sample(frame_rgb, point, radius=2, h_tol=10, s_tol=70, v_tol=70):
    """HSV range(s) around the colour sampled near pixel ``point`` = (x, y) of an RGB frame.

    Hue wraps at 180 in OpenCV, so a hue near 0/180 yields two ranges. Returns (ranges, mean_hsv).
    """
    h, w = frame_rgb.shape[:2]
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise TrackingError("Sample frame must be an RGB image with three channels")
    if radius < 0 or h_tol < 0 or s_tol < 0 or v_tol < 0:
        raise TrackingError("Sampling radius and HSV tolerances cannot be negative")
    x, y = int(round(point[0])), int(round(point[1]))
    if not (0 <= x < w and 0 <= y < h):
        raise TrackingError(f"Sample point {(x, y)} is outside the {w}x{h} frame")
    patch = frame_rgb[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
    usable = (hsv[:, 1] >= 35) & (hsv[:, 2] >= 35)
    if not np.any(usable) or np.count_nonzero(usable) / len(hsv) < 0.1:
        raise TrackingError("Sample is too dark or unsaturated to identify a reliable colour. "
                            "Click the coloured part of the object, not a highlight or background.")
    colour_pixels = hsv[usable]
    angles = colour_pixels[:, 0] / 180.0 * 2 * np.pi
    sin_mean, cos_mean = np.sin(angles).mean(), np.cos(angles).mean()
    if np.hypot(sin_mean, cos_mean) < 0.3:
        raise TrackingError("Sample contains mixed colours. Click a smaller area on the object.")
    mean_angle = np.arctan2(sin_mean, cos_mean) % (2 * np.pi)
    hm = mean_angle / (2 * np.pi) * 180.0
    sm, vm = float(np.median(colour_pixels[:, 1])), float(np.median(colour_pixels[:, 2]))
    if sm < 35 or vm < 35:
        raise TrackingError("Sample is too dark or unsaturated to identify a reliable colour. "
                            "Click the coloured part of the object, not a highlight or background.")
    slo, shi = int(max(sm - s_tol, 30)), 255
    vlo, vhi = int(max(vm - v_tol, 30)), 255
    lo, hi = hm - h_tol, hm + h_tol
    ranges = []
    if lo < 0:
        ranges.append(((0, slo, vlo), (int(min(hi, 180)), shi, vhi)))
        ranges.append(((int(max(180 + lo, 0)), slo, vlo), (180, shi, vhi)))
    elif hi > 180:
        ranges.append(((int(max(lo, 0)), slo, vlo), (180, shi, vhi)))
        ranges.append(((0, slo, vlo), (int(min(hi - 180, 180)), shi, vhi)))
    else:
        ranges.append(((int(max(lo, 0)), slo, vlo), (int(min(hi, 180)), shi, vhi)))
    return tuple(ranges), (float(hm), sm, vm)


def mask_preview(frame_rgb, hsv_ranges, roi=None, morphology_kernel=1):
    """Binary mask (uint8 0/255) the tracker would see on this frame (ROI applied)."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    m = _clean_mask(_mask(bgr, hsv_ranges), morphology_kernel)
    if roi is not None:
        x, y, w, h = (int(v) for v in roi)
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > m.shape[1] or y + h > m.shape[0]:
            raise TrackingError(f"ROI {roi} is outside the {m.shape[1]}x{m.shape[0]} frame")
        keep = np.zeros_like(m)
        keep[y:y + h, x:x + w] = 255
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
