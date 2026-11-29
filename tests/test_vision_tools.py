"""Computer-vision helpers used by the Experiment Lab (colour sampling, calibration, kinematics)."""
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
