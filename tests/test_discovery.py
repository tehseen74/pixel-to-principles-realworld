import numpy as np
import pytest
from helpers import analytic_tracks, G
from src import discovery as D, evaluation as E

SMALL = dict(generations=8, pop=300)           # tiny GP: tests check plumbing/invariants, not final science


# ---------------------------------------------------------------- parameter estimation
def test_linear_head_estimator_is_biased_by_acceleration():
    """Documents WHY the old estimator hurt: the slope over a window starting at t=0 estimates the
    velocity at the window centre, so vy is low by ~ g * mean(t_window)."""
    t = np.arange(30) / 30
    tr = np.column_stack([t, 1 + 2 * t, 5 + 4 * t - 0.5 * G * t ** 2])
    lin = D.est_params(tr, k=6, method="linear_head")["vy"]
    assert lin == pytest.approx(4 - G * t[:6].mean(), abs=1e-6)       # exact for a parabola
    assert D.est_params(tr, 10, "poly_head")["vy"] == pytest.approx(4.0, abs=1e-6)


@pytest.mark.parametrize("k", [8, 10, 15])
def test_poly_head_recovers_initial_conditions_noiseless(k):
    t = np.arange(30) / 30
    x0, y0, vx, vy = 2.0, 5.0, 3.0, 4.0
    tr = np.column_stack([t, x0 + vx * t, y0 + vy * t - 0.5 * G * t ** 2])
    p = D.est_params(tr, k=k, method="poly_head")
    assert p == pytest.approx(dict(x0=x0, y0=y0, vx=vx, vy=vy), abs=1e-6)


def test_poly_head_is_better_than_linear_head_on_noisy_data():
    rng = np.random.default_rng(3); t = np.arange(30) / 30
    errs = {"linear_head": [], "poly_head": []}
    for _ in range(20):
        vy = rng.uniform(-1, 6)
        tr = np.column_stack([t, 1 + 2 * t, 5 + vy * t - 0.5 * G * t ** 2 + rng.normal(0, 0.01, 30)])
        for m in errs:
            errs[m].append(abs(D.est_params(tr, 10, m)["vy"] - vy))
    assert np.mean(errs["poly_head"]) < 0.5 * np.mean(errs["linear_head"])


def test_estimator_validation_errors():
    tr = analytic_tracks(1)["e0"]
    with pytest.raises(ValueError):
        D.est_params(tr, 6, "nonsense")
    with pytest.raises(ValueError):
        D.est_params(tr[:2], 6, "poly_head")            # < deg+1 frames
    p = D.est_params(tr[:3], 10, "linear_head")          # k clipped to available frames
    assert set(p) == {"x0", "y0", "vx", "vy"}


def test_estimator_uses_time_relative_to_first_frame():
    tr = analytic_tracks(1)["e0"].copy()
    shifted = tr.copy(); shifted[:, 0] += 5.0
    assert D.est_params(tr, 10, "poly_head") == pytest.approx(D.est_params(shifted, 10, "poly_head"))


# ---------------------------------------------------------------- symbolic regression
def test_design_matrix_shape_and_columns():
    tr = analytic_tracks(3)
    X, Y = D.design(tr, "y", D.RECOMMENDED_EST)
    assert X.shape == (90, 5) and Y.shape == (90,)
    X2, Y2 = D.design(tr, "x", D.RECOMMENDED_EST)
    assert np.allclose(Y2, np.concatenate([v[:, 1] for v in tr.values()]))
    assert D.NAMES == ["t", "x0", "y0", "vx", "vy"]


def test_gplearn_discovery_horizontal_is_accurate():
    tr = analytic_tracks(8, seed=2)
    sr = D.discover(tr, "x", seed=0, est=D.RECOMMENDED_EST, pop=600, generations=15)
    pred = np.concatenate([D.predict(sr, v) for v in tr.values()])
    assert E.metrics(np.concatenate([v[:, 1] for v in tr.values()]), pred)["RMSE"] < 0.05


def test_constant_refit_never_worsens_fit():
    tr = analytic_tracks(8, seed=2)
    est = D.RECOMMENDED_EST
    sr = D.discover(tr, "y", seed=1, est=est, **SMALL)
    X, Y = D.design(tr, "y", est)
    before = np.sqrt(np.mean((sr.predict(X) - Y) ** 2))
    m = D.to_model(sr, X, Y, est)
    after = np.sqrt(np.mean((m.predict_X(X) - Y) ** 2))
    assert after <= before + 1e-9


def test_anchored_fit_recovers_gravity_term_from_support():
    """Given only the support {t^2}, joint refinement recovers -g/2 from NOISY data."""
    tr = analytic_tracks(10, noise=0.01, seed=4)
    m = D.fit_anchored([(2, 0, 0, 0, 0)], tr, "y", D.RECOMMENDED_EST)
    assert m.coefs[0] == pytest.approx(-0.5 * G, rel=0.03)
    assert E.coefficient_report(m.expr)["t**2"] == pytest.approx(-0.5 * G, rel=0.03)


def test_anchored_x_is_exactly_linear():
    tr = analytic_tracks(8, noise=0.0, seed=5)
    m = D.fit_anchored([], tr, "x", D.RECOMMENDED_EST)
    assert str(m) == "t*vx + x0"
    for v in tr.values():
        assert np.allclose(m.predict(v), v[:, 1], atol=1e-6)


def test_prune_removes_spurious_terms():
    tr = analytic_tracks(10, noise=0.005, seed=6)
    est = D.RECOMMENDED_EST
    fit = {k: tr[k] for k in list(tr)[:7]}; val = {k: tr[k] for k in list(tr)[7:]}
    support = [(2, 0, 0, 0, 0), (3, 0, 0, 0, 0), (1, 0, 1, 0, 0)]          # t^2 (real), t^3 and t*y0 (spurious)
    m, r = D.prune_anchored(support, fit, val, "y", est, tol=0.05)
    terms = E.coefficient_report(m.expr)
    assert "t**2" in terms and "t**3" not in terms and "t*y0" not in terms
    assert terms["t**2"] == pytest.approx(-0.5 * G, rel=0.05)


def test_selection_runs_and_never_sees_test_experiments():
    tr = analytic_tracks(8, noise=0.005, seed=7)
    m, cands = D.discover_select_anchored(tr, "y", seeds=(0,), parsimonies=(0.01,), est=D.RECOMMENDED_EST, **SMALL)
    assert len(cands) == 1 and m.info["n_candidates"] == 1
    assert set(m.info["val_ids"]) <= set(tr)
    assert np.isfinite(m.info["selected"]["val_rmse"])


def test_model_str_and_complexity():
    m = D.Model([(0, 0, 1, 0, 0), (1, 0, 0, 0, 1)], np.array([1.0, 1.0]))
    assert E.complexity(m)["n_terms"] == 2 and "y0" in str(m) and "t*vy" in str(m)


# ---------------------------------------------------------------- held-out experiment evaluation
def test_heldout_evaluation_protocol():
    tr = analytic_tracks(10, noise=0.005, seed=8)
    ids = sorted(tr); test_ids = ids[:3]
    train = {k: tr[k] for k in ids if k not in test_ids}; test = {k: tr[k] for k in test_ids}
    assert not set(train) & set(test)
    est = D.RECOMMENDED_EST
    m = D.fit_anchored([(2, 0, 0, 0, 0)], train, "y", est)
    Xtr, _ = D.design(train, "y", est)
    assert len(Xtr) == sum(len(v) for v in train.values())              # no test rows in training design
    for v in test.values():
        fm = E.forecast_metrics(v, 2, D.predict(m, v), est.k)
        assert fm["forecast"]["RMSE"] < 0.05 and fm["head"]["RMSE"] < 0.05
    assert E.forecast_metrics(test[test_ids[0]][:est.k], 2, np.zeros(est.k), est.k)["forecast"] is None


def test_param_errors_and_coefficient_report():
    assert E.param_errors(dict(x0=1, y0=2, vx=3, vy=4), dict(x0=1, y0=2.5, vx=3, vy=3)) == dict(x0=0, y0=0.5, vx=0, vy=1)
    import sympy as sp
    t = sp.Symbol("t"); y0 = sp.Symbol("y0")
    assert E.coefficient_report(y0 - 4.905 * t ** 2) == {"y0": 1.0, "t**2": -4.905}
    assert E.coefficient_report(sp.Integer(0)) == {}


# ---------------------------------------------------------------- reproducibility
def test_discovery_is_reproducible_for_a_seed_and_differs_across_seeds():
    tr = analytic_tracks(6, noise=0.005, seed=9)
    a = D.discover(tr, "y", seed=3, est=D.RECOMMENDED_EST, **SMALL)
    b = D.discover(tr, "y", seed=3, est=D.RECOMMENDED_EST, **SMALL)
    c = D.discover(tr, "y", seed=4, est=D.RECOMMENDED_EST, **SMALL)
    assert str(a._program) == str(b._program)
    assert str(a._program) != str(c._program)


def test_anchored_selection_is_reproducible():
    tr = analytic_tracks(8, noise=0.005, seed=10)
    kw = dict(seeds=(0,), parsimonies=(0.01,), est=D.RECOMMENDED_EST, **SMALL)
    a, _ = D.discover_select_anchored(tr, "y", **kw)
    b, _ = D.discover_select_anchored(tr, "y", **kw)
    assert str(a) == str(b)
