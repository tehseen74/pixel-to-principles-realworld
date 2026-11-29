"""Library, split logic, discovery orchestration, export (the video-to-equation workflow)."""
import json
import zipfile

import numpy as np
import pytest

from src import synth, vision, workflow as W
from helpers import analytic_tracks


def _track(v, fps, ppm, o):
    return vision.track(v, fps=fps, px_per_m=ppm, origin=o)


def test_library_roundtrip_and_validation(tmp_path):
    lib = W.Library(tmp_path)
    tr = next(iter(analytic_tracks(1).values()))
    eid = lib.save_experiment("My test!", tr, kind="projectile")
    assert eid == "My_test" and np.allclose(lib.load_track(eid), tr)
    assert lib.save_experiment("My test!", tr) == "My_test_2"           # no overwrite
    assert lib.meta(eid)["source"] == "uploaded"
    with pytest.raises(W.WorkflowError):
        lib.save_experiment("bad", np.array([[0, 1, np.nan]] * 5))
    lib.delete_experiment(eid)
    assert eid not in [m["id"] for m in lib.list_experiments()]


def test_import_synthetic_uses_manifest_only_and_labels_source(tmp_path):
    data = tmp_path / "data"
    synth.generate(out=data / "synthetic", n=4, seed=0)
    (data / "metadata" / synth.GT_NAME).unlink()                         # prove ground truth is not needed
    lib = W.Library(tmp_path / "ws")
    assert len(lib.import_synthetic(data, _track)) == 4
    assert lib.import_synthetic(data, _track) == []
    assert all(m["source"] == "synthetic" for m in lib.list_experiments())


def test_real_world_experiments_persist_with_source_for_discovery_selection(tmp_path):
    root = tmp_path / "workspace"
    lib = W.Library(root)
    tracks = analytic_tracks(4)
    ids = []
    for i, track in enumerate(tracks.values()):
        ids.append(lib.save_experiment(
            f"real-world-{i}", track, source="real-world",
            meta=dict(dataset="Morpheus", tracking=dict(px_per_m=100.0)),
        ))

    reopened = W.Library(root)
    selected = [m for m in reopened.list_experiments() if m["source"] == "real-world"]
    assert len(selected) == W.MIN_EXPERIMENTS
    assert {m["id"] for m in selected} == set(ids)
    assert all(np.array_equal(reopened.load_track(eid), tracks[key])
               for eid, key in zip(ids, tracks))
    assert all(reopened.meta(eid)["tracking"]["px_per_m"] == 100.0 for eid in ids)


def test_choose_split_rules():
    ids = [f"e{i}" for i in range(8)]
    tr, te = W.choose_split(ids, test_fraction=0.25, seed=1)
    assert len(te) == 2 and not set(tr) & set(te) and set(tr) | set(te) == set(ids)
    assert W.choose_split(ids, test_ids=("e1",))[1] == ["e1"]
    with pytest.raises(W.WorkflowError):
        W.choose_split(ids[:3])
    with pytest.raises(W.WorkflowError):
        W.choose_split(ids, test_ids=("nope",))
    with pytest.raises(W.WorkflowError):
        W.choose_split(ids[:4], test_ids=("e0", "e1"))                   # leaves only 2 training experiments


def test_run_discovery_rejects_short_tracks():
    tracks = analytic_tracks(6, n_frames=6)
    with pytest.raises(W.WorkflowError):
        W.run_discovery(tracks, W.DiscoveryConfig())


def test_video_to_equation_end_to_end(tmp_path):
    """Videos -> tracks -> library -> discovery (+optional anchored) -> held-out metrics -> export."""
    pytest.importorskip("gplearn")
    data = tmp_path / "data"
    synth.generate(out=data / "synthetic", n=8, seed=0, noise_levels=(0.0, 0.5))
    lib = W.Library(tmp_path / "ws")
    lib.import_synthetic(data, _track)
    tracks = {m["id"]: lib.load_track(m["id"]) for m in lib.list_experiments()}
    cfg = W.DiscoveryConfig(**W.DiscoveryConfig.PRESETS["Quick (seconds-minutes)"], anchored=True)
    res = W.run_discovery(tracks, cfg)
    assert not set(res["train_ids"]) & set(res["test_ids"]) and res["test_ids"]
    kinds = {(m["target"], m["kind"]) for m in res["models"]}
    assert kinds == {("y", "unconstrained"), ("x", "unconstrained"), ("y", "anchored"), ("x", "anchored")}
    for m in res["models"]:
        assert m["imposed_structure"] == (m["kind"] == "anchored")
        assert "held-out test" in m["summary"] and np.isfinite(m["summary"]["held-out test"]["RMSE"])
    ya = next(m for m in res["models"] if (m["target"], m["kind"]) == ("y", "anchored"))
    assert ya["summary"]["held-out test"]["RMSE"] < 0.5                  # sanity, not a science claim
    live = res["_models"][("y", "unconstrained")]
    ns = W.noise_sensitivity(live, {k: tracks[k] for k in res["test_ids"]}, "y", cfg.estimator_obj(), repeats=2)
    assert len(ns) == 4
    lib.save_run(W.strip_models(res))
    assert lib.load_run(res["run_id"])["test_ids"] == res["test_ids"]
    out = W.export_bundle(res, tmp_path / "b.zip")
    with zipfile.ZipFile(out) as z:
        assert {"run.json", "models.csv", "per_experiment_metrics.csv", "coefficients.csv"} <= set(z.namelist())
        json.loads(z.read("run.json"))
