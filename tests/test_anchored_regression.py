"""Regression for tests/test_workflow.py::test_video_to_equation_end_to_end (held-out RMSE 1.54 > 0.5).

Root cause: the anchored model is  target = p0 + v*t + sum_j c_j*mono_j  and can only express the monomials in
its free support. When the GP stage returns an expression whose expanded support has no pure-time term, the
anchored model collapses to straight-line motion and cannot represent a parabola.

These tests replace only the (stochastic, gplearn-dependent) GP stage by a fixed, deliberately poor support
and check everything downstream (fitting, pruning, held-out evaluation) on real tracked synthetic videos.
They do not need gplearn.
"""
import types
from pathlib import Path

import numpy as np

from src import discovery as D, synth, vision, workflow as W


def _tracks(tmp_path, n=8, seed=0):
    data = tmp_path / "data"
    synth.generate(out=data / "synthetic", n=n, seed=seed, noise_levels=(0.0, 0.5))
    lib = W.Library(tmp_path / "ws")
    lib.import_synthetic(data, lambda v, f, p, o: vision.track(v, fps=f, px_per_m=p, origin=o))
    return {m["id"]: lib.load_track(m["id"]) for m in lib.list_experiments()}


def _poor_gp(monkeypatch, support):
    """GP stage stand-in: ignores data and returns ``support`` (monomial exponent tuples)."""
    monkeypatch.setattr(D, "discover", lambda *a, **k: types.SimpleNamespace(_program="stub"))
    monkeypatch.setattr(D, "to_model", lambda sr, X, Y, est: D.Model(list(support), np.zeros(len(support)), est))


def _split(tracks):
    cfg = W.DiscoveryConfig()
    tr, te = W.choose_split(sorted(tracks), cfg.test_ids, cfg.test_fraction, cfg.split_seed)
    return {k: tracks[k] for k in tr}, {k: tracks[k] for k in te}, cfg.estimator_obj()


def test_gp_support_without_time_term_cannot_fit_a_parabola_without_the_library(tmp_path, monkeypatch):
    """Documents the failure mode: this is what produced held-out RMSE ~1.5."""
    train, test, est = _split(_tracks(tmp_path))
    _poor_gp(monkeypatch, [(1, 0, 1, 0, 0)])                       # t*y0 only
    m, _ = D.discover_select_anchored(train, "y", seeds=(0,), parsimonies=(0.01,), est=est, library_powers=())
    assert D._val_rmse(m, test, "y") > 1.0


def test_time_power_library_rescues_poor_gp_support_with_clean_heldout_split(tmp_path, monkeypatch):
    tracks = _tracks(tmp_path)
    train, test, est = _split(tracks)
    assert not set(train) & set(test)
    _poor_gp(monkeypatch, [(1, 0, 1, 0, 0)])
    m, cands = D.discover_select_anchored(train, "y", seeds=(0,), parsimonies=(0.01,), est=est)
    assert D._val_rmse(m, test, "y") < 0.5
    assert m.info["library_powers"] == list(D.TIME_POWERS)
    assert set(m.info["val_ids"]) <= set(train)                     # selection used training experiments only
    c2 = dict(zip(m.monos, m.coefs)).get((2, 0, 0, 0, 0))
    assert c2 is not None and -5.3 < c2 < -4.5                      # coefficient came from data (~ -g/2 = -4.905)


def test_test_experiments_never_reach_fitting(tmp_path, monkeypatch):
    tracks = _tracks(tmp_path)
    train, test, est = _split(tracks)
    seen = []
    orig = D.fit_anchored
    monkeypatch.setattr(D, "fit_anchored", lambda monos, trk, *a, **k: (seen.append(set(trk)), orig(monos, trk, *a, **k))[1])
    _poor_gp(monkeypatch, [(1, 0, 1, 0, 0)])
    D.discover_select_anchored(train, "y", seeds=(0,), parsimonies=(0.01,), est=est)
    assert seen and all(not (s & set(test)) for s in seen)


def test_horizontal_anchored_model_is_uniform_motion(tmp_path, monkeypatch):
    tracks = _tracks(tmp_path)
    train, test, est = _split(tracks)
    _poor_gp(monkeypatch, [(1, 0, 1, 0, 0)])
    m, _ = D.discover_select_anchored(train, "x", seeds=(0,), parsimonies=(0.01,), est=est)
    assert D._val_rmse(m, test, "x") < 0.1


def test_unconstrained_polynomial_model_recovers_parabola_with_correct_support(tmp_path):
    """Unconstrained path: with t^2 in the support the plain least-squares model generalises to held-out tracks."""
    tracks = _tracks(tmp_path)
    train, test, est = _split(tracks)
    X, Y = D.design(train, "y", est)
    mono = [(0, 0, 1, 0, 0), (1, 0, 0, 0, 1), (2, 0, 0, 0, 0)]
    m = D.Model(mono, np.zeros(3), est)
    m.coefs = np.linalg.lstsq(m._cols(X), Y, rcond=None)[0]
    assert D._rmse(*(lambda Xt, Yt: (Yt, m.predict_X(Xt)))(*D.design(test, "y", est))) < 0.2
    assert abs(m.coefs[2] + 4.905) < 0.4


def test_run_ids_do_not_overwrite_each_other(tmp_path):
    lib = W.Library(tmp_path)
    res = dict(run_id="run_X", created="t", train_ids=["a"], test_ids=["b"], config=dict(anchored=False), models=[])
    a = lib.save_run(dict(res)); b = lib.save_run(dict(res))
    assert a != b and {r["run_id"] for r in lib.list_runs()} == {a, b}
