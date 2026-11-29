import cv2, warnings
import numpy as np
import pytest
from src import synth, vision


def _write(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return path


def _ball_video(path, n=20, color=(0, 0, 255), start=(100, 100), step=(5, 3), extra=None, fps=30):
    frames = []
    for i in range(n):
        f = np.full((240, 320, 3), 30, np.uint8)
        cv2.circle(f, (start[0] + step[0] * i, start[1] + step[1] * i), 8, color, -1)
        if extra:
            extra(f)
        frames.append(f)
    return _write(path, frames, fps)


def test_invalid_inputs(tmp_path):
    bad = tmp_path / "bad.mp4"; bad.write_bytes(b"nope")
    empty = tmp_path / "empty.mp4"; empty.write_bytes(b"")
    for p in (bad, empty, tmp_path / "missing.mp4"):
        with pytest.raises(vision.TrackingError):
            vision.track(p)
    assert issubclass(vision.TrackingError, ValueError)


def test_blank_video_no_object(tmp_path):
    p = _write(tmp_path / "blank.mp4", [np.full((240, 320, 3), 30, np.uint8)] * 20)
    with pytest.raises(vision.TrackingError, match="only 0"):
        vision.track(p)


def test_too_few_frames(tmp_path):
    p = _ball_video(tmp_path / "short.mp4", n=5)
    with pytest.raises(vision.TrackingError, match="need >="):
        vision.track(p)
    assert len(vision.track(p, min_frames=3)) == 5            # threshold is configurable


def test_object_lost_most_of_the_time(tmp_path):
    frames = []
    for i in range(30):
        f = np.full((240, 320, 3), 30, np.uint8)
        if i < 10:
            cv2.circle(f, (100 + 4 * i, 100), 8, (0, 0, 255), -1)
        frames.append(f)
    p = _write(tmp_path / "lost.mp4", frames)
    with pytest.raises(vision.TrackingError, match="min_detection_rate"):
        vision.track(p)
    assert len(vision.track(p, min_detection_rate=0.3)) == 10


def test_bad_configuration(tmp_path):
    p = _ball_video(tmp_path / "ok.mp4")
    for kw in (dict(px_per_m=0), dict(px_per_m=-3), dict(px_per_m=float("nan")),
               dict(origin=(1,)), dict(origin=(float("inf"), 0)), dict(fps=0), dict(fps=-5)):
        with pytest.raises(vision.TrackingError):
            vision.track(p, **kw)


def test_coordinate_extraction_geometry(tmp_path):
    p = _ball_video(tmp_path / "ok.mp4", start=(100, 200), step=(6, 1))
    r = vision.track_video(p, px_per_m=20.0, origin=(40, 220), fps=30)
    assert r.n_detected == r.n_frames == 20 and r.detection_rate == 1.0
    t, x, y = r.data.T
    assert t[0] == 0 and np.allclose(np.diff(t), 1 / 30)
    assert x[0] == pytest.approx((100 - 40) / 20, abs=0.05)         # x to the right
    assert y[0] == pytest.approx((220 - 200) / 20, abs=0.05)        # y is up
    assert np.allclose(np.diff(x), 6 / 20, atol=0.05)
    assert np.allclose(np.diff(y), -1 / 20, atol=0.05)              # moving down in the image => y falls


def test_scale_and_origin_are_configurable(tmp_path):
    p = _ball_video(tmp_path / "ok.mp4")
    a = vision.track(p, px_per_m=20.0, origin=(0, 240))
    b = vision.track(p, px_per_m=40.0, origin=(0, 240))
    c = vision.track(p, px_per_m=20.0, origin=(20, 240))
    assert np.allclose(a[:, 1:], 2 * b[:, 1:])
    assert np.allclose(c[:, 1], a[:, 1] - 1.0) and np.allclose(c[:, 2], a[:, 2])


def test_fps_override_and_invalid_fps_fallback(tmp_path):
    p = _ball_video(tmp_path / "ok.mp4")
    assert vision.track(p, fps=60)[1, 0] == pytest.approx(1 / 60)
    assert vision.track_video(p).fps == pytest.approx(30, abs=0.5)


def test_other_colour_via_hsv_range(tmp_path):
    p = _ball_video(tmp_path / "blue.mp4", color=(255, 0, 0))     # BGR blue
    with pytest.raises(vision.TrackingError):
        vision.track(p)                                           # default is red
    blue = (((100, 120, 80), (130, 255, 255)),)
    assert len(vision.track(p, hsv_ranges=blue)) == 20


def test_stray_pixels_are_ignored_largest_blob_wins(tmp_path):
    def speck(f):
        f[10:13, 10:13] = (0, 0, 255)                             # 9-px red speck in the corner
    p = _ball_video(tmp_path / "speck.mp4", extra=speck)
    tr = vision.track(p, origin=(0, 240), px_per_m=1.0)
    assert tr[0, 1] == pytest.approx(100, abs=1.5)                # centroid of the ball, not of ball+speck


def test_roi_restricts_search(tmp_path):
    def other(f):
        cv2.circle(f, (280, 40), 8, (0, 0, 255), -1)             # second red object outside ROI
    p = _ball_video(tmp_path / "two.mp4", extra=other, start=(60, 150), step=(2, 1))
    tr = vision.track(p, origin=(0, 240), px_per_m=1.0, roi=(0, 100, 200, 140))
    assert tr[0, 1] == pytest.approx(60, abs=1.5) and tr[0, 2] == pytest.approx(90, abs=1.5)
    with pytest.raises(vision.TrackingError):
        vision.track(p, roi=(250, 0, 60, 60), min_frames=30)


def test_roi_detections_keep_full_frame_pixel_coordinates(tmp_path):
    p = _ball_video(tmp_path / "roi-offset.mp4", start=(115, 145), step=(2, 1))
    result = vision.track_video(p, px_per_m=10, origin=(0, 240), roi=(50, 80, 200, 140))
    assert result.pixels[0] == pytest.approx((115, 145), abs=1.5)
    assert result.data[0, 1] == pytest.approx(11.5, abs=0.15)
    assert result.data[0, 2] == pytest.approx(9.5, abs=0.15)


def test_temporal_continuity_avoids_large_blob_and_keeps_real_gaps_sparse(tmp_path):
    frames = []
    for i in range(30):
        frame = np.full((240, 320, 3), 30, np.uint8)
        if i not in (10, 11):
            cv2.circle(frame, (60 + 4 * i, 130), 8, (0, 0, 255), -1)
        if i >= 1:
            cv2.circle(frame, (270, 30), 15, (0, 0, 255), -1)
        frames.append(frame)
    path = _write(tmp_path / "continuity-gaps.mp4", frames)
    result = vision.track_video(path, origin=(0, 240), px_per_m=1, max_link_distance=20,
                                min_detection_rate=0.5)
    assert result.n_detected == 28
    assert not {10, 11} & set(result.frame_indices)
    row = int(np.where(result.frame_indices == 12)[0][0])
    assert result.pixels[row, 0] == pytest.approx(108, abs=2)
    assert result.data[row, 0] == pytest.approx(12 / 30)


def test_tracker_recovers_synthetic_ground_truth(tmp_path):
    for m in synth.generate(out=tmp_path, n=4, seed=2, noise_levels=(0.0,)):
        tr = vision.track(m["video"])
        t = tr[:, 0]
        assert len(tr) == m["n_frames"]
        assert np.allclose(tr[:, 1], m["x0"] + m["vx"] * t, atol=0.03)
        assert np.allclose(tr[:, 2], m["y0"] + m["vy"] * t - 0.5 * m["g"] * t ** 2, atol=0.03)
