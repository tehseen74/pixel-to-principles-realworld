"""Computer-vision helpers used by the Experiment Lab (colour sampling, calibration, kinematics)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import synth, vision
from helpers import analytic_tracks


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    d = tmp_path_factory.mktemp("vid")
    meta = synth.generate(out=d, n=2, seed=3, noise_levels=(0.0,))
    return meta[0]["video"]


def test_video_info_and_frame(video):
    info = vision.video_info(video)
    assert (info["width"], info["height"]) == (640, 480) and info["fps_reported"] and info["n_frames"] > 5
    assert vision.read_frame(video, 0).shape == (480, 640, 3)
    with pytest.raises(vision.TrackingError):
        vision.read_frame(video, 10_000)


def test_track_returns_pixels_and_sampled_colour_tracks_same_object(video):
    r = vision.track_video(video)
    assert r.pixels.shape == (r.n_detected, 2)
    frame = vision.read_frame(video, 0)
    ranges, _ = vision.hsv_ranges_from_sample(frame, r.pixels[0])
    r2 = vision.track_video(video, hsv_ranges=ranges)
    assert r2.n_detected == r.n_detected and np.abs(r2.data - r.data).max() < 0.05


def test_sampling_grey_background_is_rejected(video):
    with pytest.raises(vision.TrackingError):
        vision.hsv_ranges_from_sample(vision.read_frame(video, 0), (5, 5))


@pytest.mark.parametrize("hsv", [(5, 220, 210), (55, 190, 180), (112, 220, 220), (160, 200, 190)])
def test_sampling_tracks_different_object_colours(tmp_path, hsv):
    bgr = cv2.cvtColor(np.uint8([[[*hsv]]]), cv2.COLOR_HSV2BGR)[0, 0]
    path = tmp_path / f"colour-{hsv[0]}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for i in range(20):
        frame = np.full((240, 320, 3), 30, np.uint8)
        cv2.circle(frame, (100 + 5 * i, 100), 8, tuple(int(c) for c in bgr), -1)
        writer.write(frame)
    writer.release()
    ranges, sampled = vision.hsv_ranges_from_sample(vision.read_frame(path, 0), (100, 100), radius=1)
    assert sampled[1] > 150 and sampled[2] > 150
    result = vision.track_video(path, hsv_ranges=ranges)
    assert result.n_detected == result.n_frames == 20
    assert result.pixels[0, 0] == pytest.approx(100, abs=1.5)


@pytest.mark.parametrize("hue", [0, 1, 179])
def test_sampled_hue_wraparound_matches_both_sides(hue):
    rgb = cv2.cvtColor(np.uint8([[[hue, 240, 220]]]), cv2.COLOR_HSV2RGB)
    frame = np.tile(rgb, (9, 9, 1))
    ranges, sampled = vision.hsv_ranges_from_sample(frame, (4, 4), radius=2, h_tol=8)
    assert len(ranges) == 2
    assert sampled[0] == pytest.approx(hue, abs=1)
    assert vision.mask_preview(frame, ranges).all()


@pytest.mark.parametrize("hsv", [(0, 0, 200), (30, 200, 25)])
def test_sampling_unsaturated_or_dark_object_is_rejected(hsv):
    rgb = cv2.cvtColor(np.uint8([[[*hsv]]]), cv2.COLOR_HSV2RGB)
    with pytest.raises(vision.TrackingError, match="dark or unsaturated"):
        vision.hsv_ranges_from_sample(np.tile(rgb, (5, 5, 1)), (2, 2), radius=1)


def test_component_click_coordinates_map_back_to_full_frame():
    assert vision.image_point_to_frame((320, 180), (640, 360), (1080, 1920, 3)) == (960, 540)
    pixels = np.array([[110, 150], [116, 153]], float)
    data = vision.pixels_to_motion(pixels, [4, 7], 30, 20, (40, 200))
    assert np.allclose(data, [[0, 3.5, 2.5], [0.1, 3.8, 2.35]])


def test_real_world_sample_tracks_falling_ball_instead_of_red_background():
    video = Path(__file__).resolve().parents[1] / "data" / "real_world" / "free_fall" / "video_0_fps30.mp4"
    if not video.exists():
        pytest.skip("Bundled real-world sample is unavailable")
    frame = vision.read_frame(video, 0)
    ranges, _ = vision.hsv_ranges_from_sample(
        frame, (640, 70), radius=2, h_tol=5, s_tol=20, v_tol=20,
    )
    result = vision.track_video(
        video, fps=30, px_per_m=1, origin=(0, 0), hsv_ranges=ranges, min_area=10,
        min_frames=1, min_detection_rate=0, morphology_kernel=3,
        max_link_distance=92, max_gap_frames=3,
    )
    steps = np.linalg.norm(np.diff(result.pixels, axis=0), axis=1)
    assert result.n_detected == result.n_frames == 44
    assert result.pixels[0, 0] == pytest.approx(640, abs=20)
    assert result.pixels[0, 1] == pytest.approx(70, abs=20)
    assert result.pixels[-1, 1] - result.pixels[0, 1] > 700
    assert steps.max() < 40


def test_wrong_colour_and_roi_fail_gracefully(video):
    with pytest.raises(vision.TrackingError):
        vision.track_video(video, hsv_ranges=vision.PRESET_COLOURS["blue"])
    with pytest.raises(vision.TrackingError):
        vision.track_video(video, roi=(600, 0, 30, 30))          # object never inside this ROI


def test_reference_calibration():
    assert vision.px_per_m_from_reference((0, 0), (80, 0), 2.0) == pytest.approx(40.0)
    with pytest.raises(vision.TrackingError):
        vision.px_per_m_from_reference((1, 1), (1, 1), 1.0)


def test_kinematics_recovers_constant_acceleration():
    tr = next(iter(analytic_tracks(1, n_frames=40).values()))
    k = vision.kinematics(tr)
    assert np.median(k.ay.iloc[2:-2]) == pytest.approx(-9.81, abs=0.05)
    assert np.allclose(k.ax.iloc[2:-2], 0, atol=1e-6)
    assert np.isfinite(vision.kinematics(tr, smooth_window=9).to_numpy()).all()
    with pytest.raises(ValueError):
        vision.kinematics(tr[:2])
