"""Original smoke tests (kept) -- see the other test_*.py files for the expanded suite."""
import numpy as np
import pytest
from src import synth, vision, evaluation as E


def test_generate_and_track(tmp_path):
    m = synth.generate(out=str(tmp_path), n=2, seed=3)
    tr = vision.track(m[0]["video"])
    assert tr.shape[1] == 3 and len(tr) >= 8
    assert abs(tr[0, 2] - m[0]["y0"]) < 0.1            # tracker recovers start height


def test_invalid_video(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"nope")
    with pytest.raises(ValueError):
        vision.track(p)


def test_metrics():
    y = np.arange(10.)
    assert E.metrics(y, y)["RMSE"] == 0
