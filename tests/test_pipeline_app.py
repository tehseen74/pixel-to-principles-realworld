import hashlib, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
import pytest
from src import synth

ROOT = Path(__file__).resolve().parent.parent
MAIN = [ROOT / "data/metadata" / synth.GT_NAME, ROOT / "reports/results.csv", ROOT / "reports/discovered.json"]


def _hash(ps): return [hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None for p in ps]


def _pipeline():
    spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "scripts/run_pipeline.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipe"); before = _hash(MAIN)
    out = _pipeline().main(["--quick", "--data-dir", str(d / "data"), "--reports-dir", str(d / "reports")])
    return d, out, before


def test_pipeline_quick_writes_everything_to_requested_dirs(quick_run):
    d, out, before = quick_run
    for f in ("results.csv", "results_baseline.csv", "discovered.json", "candidates.json"):
        assert (d / "reports" / f).exists()
    assert (d / "data/metadata" / synth.GT_NAME).exists()
    assert _hash(MAIN) == before                      # main experiment artefacts untouched


def test_pipeline_heldout_split_and_metadata(quick_run):
    d, out, _ = quick_run
    df = pd.read_csv(d / "reports/results.csv")
    test_ids = set(out["test_ids"]); assert len(test_ids) == 4
    assert set(df[df.split == "TEST (unseen)"].exp) == test_ids
    assert not set(df[df.split == "train"].exp) & test_ids
    gt = json.load(open(d / "data/metadata" / synth.GT_NAME))
    assert "pytest" not in json.dumps(gt) and str(d) not in json.dumps(gt)         # no absolute temp paths
    assert {"MAE", "RMSE", "R2", "forecast_RMSE"} <= set(df.columns)


def test_pipeline_is_reproducible(quick_run, tmp_path):
    d, out, _ = quick_run
    out2 = _pipeline().main(["--quick", "--data-dir", str(tmp_path / "data"), "--reports-dir", str(tmp_path / "reports")])
    assert out2["y"] == out["y"] and out2["x"] == out["x"] and out2["test_ids"] == out["test_ids"]
    a = pd.read_csv(d / "reports/results.csv"); b = pd.read_csv(tmp_path / "reports/results.csv")
    pd.testing.assert_frame_equal(a, b)


def test_app_runs_without_exceptions(quick_run, monkeypatch, tmp_path):
    """Every page of the 7-page app renders with an empty workspace (graceful empty states)."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PIXELS_WORKSPACE", str(tmp_path / "ws"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    for page in ("Experiment Lab", "Motion Analysis", "Equation Discovery", "Scientific Validation",
                 "Experiment Library", "Methodology", "Home"):
        at.session_state["nav"] = page
        at.run()
        assert not at.exception, page
