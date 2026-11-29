"""Symbolic regression (gplearn GP) over measured trajectories from MANY experiments.

Stage 1: experiment-level parameters (x0, y0, vx, vy) are estimated from the first frames of
         each track, WITHOUT assuming a physical law (``est_params``).
Stage 2: ONE shared expression over (t, x0, y0, vx, vy) -> coordinate is evolved on training
         experiments only (``discover``), optionally with constant re-fitting, term pruning and
         multi-seed candidate selection on held-out *training* experiments (``discover_select``).

Backwards compatible: ``discover`` returns a fitted gplearn ``SymbolicRegressor`` (use ``._program``);
``predict(sr, tr)`` works for it. Selected models are ``Model`` objects with the same ``predict``.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

NAMES = ["t", "x0", "y0", "vx", "vy"]
SYMS = {n: sp.Symbol(n) for n in NAMES}


# ----------------------------------------------------------------------------- stage 1
def est_params(tr, k=6, method="linear_head", deg=2):
    """Experiment-level initial conditions from the first ``k`` frames of ``tr`` (t, x, y).

    method="linear_head": degree-1 fit (original). Biased when the object accelerates, because
        the slope over a window starting at t=0 estimates the velocity at the window centre.
    method="poly_head":  degree-``deg`` (default 2) fit over the head window; value and slope at
        t=0 are the intercept and linear coefficient. Assumes only smoothness, not a specific law.
    """
    t, x, y = tr[:, 0], tr[:, 1], tr[:, 2]
    k = min(k, len(t))
    d = 1 if method == "linear_head" else deg
    if method not in ("linear_head", "poly_head"):
        raise ValueError(f"unknown method {method!r}")
    if k < d + 1:
        raise ValueError(f"need at least {d + 1} frames for degree {d}, got {k}")
    tt = t[:k] - t[0]
    px = np.polyfit(tt, x[:k], d)
    py = np.polyfit(tt, y[:k], d)
    return dict(x0=float(px[-1]), y0=float(py[-1]), vx=float(px[-2]), vy=float(py[-2]))


class ParamEstimator:
    def __init__(self, k=6, method="linear_head", deg=2):
        self.k, self.method, self.deg = k, method, deg

    def __call__(self, tr):
        return est_params(tr, self.k, self.method, self.deg)

    def __repr__(self):
        return f"ParamEstimator(k={self.k}, method={self.method!r}, deg={self.deg})"


DEFAULT_EST = ParamEstimator(6, "linear_head")                 # original behaviour
RECOMMENDED_EST = ParamEstimator(10, "poly_head", 2)           # chosen from experiments, see CHANGELOG


def _row(t, p):
    return [t, p["x0"], p["y0"], p["vx"], p["vy"]]


def design(tracks, target, est=None):
    est = est or DEFAULT_EST
    X, Y = [], []
    for tr in tracks.values():
        p = est(tr)
        for t, x, y in tr:
            X.append(_row(t, p))
            Y.append(x if target == "x" else y)
    return np.array(X), np.array(Y)


def _design_one(tr, est):
    p = est(tr)
    return np.array([_row(t, p) for t in tr[:, 0]])


# ----------------------------------------------------------------------------- gplearn
def discover(tracks, target, generations=40, pop=1500, seed=0, parsimony=0.002,
             function_set=("add", "sub", "mul"), est=None, const_range=(-12, 12)):
    """Fit a gplearn SymbolicRegressor on ``tracks`` (training experiments only)."""
    from gplearn.genetic import SymbolicRegressor          # lazy: keeps the rest of the module importable
    X, Y = design(tracks, target, est)
    sr = SymbolicRegressor(population_size=pop, generations=generations, function_set=tuple(function_set),
                           const_range=const_range, parsimony_coefficient=parsimony, p_crossover=0.6,
                           p_subtree_mutation=0.1, p_hoist_mutation=0.05, p_point_mutation=0.2,
                           max_samples=0.9, feature_names=NAMES, random_state=seed, n_jobs=1,
                           verbose=0, stopping_criteria=1e-6)
    sr.est_ = est or DEFAULT_EST
    return sr.fit(X, Y)


def predict(sr, tr, est=None):
    est = est or getattr(sr, "est_", None) or DEFAULT_EST
    if isinstance(sr, Model):
        return sr.predict(tr)
    return sr.predict(_design_one(tr, est))


# ----------------------------------------------------------------------------- program utils
_FUN = {"add": np.add, "sub": np.subtract, "mul": np.multiply,
        "div": lambda a, b: np.where(np.abs(b) > 1e-3, a / np.where(np.abs(b) > 1e-3, b, 1.0), 1.0),
        "neg": np.negative}


def _eval(prog, X, consts):
    """Evaluate a gplearn prefix program with replaceable constants."""
    pos = [0, 0]

    def rec():
        node = prog[pos[0]]; pos[0] += 1
        if isinstance(node, (int, np.integer)):
            return X[:, node]
        if isinstance(node, float):
            c = consts[pos[1]]; pos[1] += 1
            return np.full(len(X), c)
        args = [rec() for _ in range(node.arity)]
        return _FUN[node.name](*args)
    return rec()


def _to_sympy(prog, consts):
    pos = [0, 0]
    sf = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "neg": lambda a: -a}

    def rec():
        node = prog[pos[0]]; pos[0] += 1
        if isinstance(node, (int, np.integer)):
            return SYMS[NAMES[node]]
        if isinstance(node, float):
            c = consts[pos[1]]; pos[1] += 1
            return sp.Float(c)
        args = [rec() for _ in range(node.arity)]
        if node.name not in sf:
            raise NotImplementedError(node.name)
        return sf[node.name](*args)
    return rec()


def refit_constants(sr, X, Y):
    """Re-optimise the numeric constants of the gplearn program on (X, Y) by least squares.
    Structure is untouched. Returns constants list."""
    prog = sr._program.program
    c0 = [n for n in prog if isinstance(n, float)]
    if not c0:
        return []
    res = least_squares(lambda c: _eval(prog, X, c) - Y, c0, method="lm")
    return list(res.x) if np.all(np.isfinite(res.x)) else c0


# ----------------------------------------------------------------------------- polynomial model
@dataclass
class Model:
    """Sparse polynomial in (t, x0, y0, vx, vy): sum_j coef_j * monomial_j."""
    monos: list                       # list of exponent tuples
    coefs: np.ndarray
    est: object = DEFAULT_EST
    info: dict = field(default_factory=dict)

    def _cols(self, X):
        return np.column_stack([np.prod(X ** np.array(m), axis=1) for m in self.monos]) if self.monos \
            else np.zeros((len(X), 0))

    def predict_X(self, X):
        return self._cols(X) @ self.coefs if self.monos else np.zeros(len(X))

    def predict(self, tr):
        return self.predict_X(_design_one(tr, self.est))

    @property
    def expr(self):
        e = sum(sp.Float(c, 6) * sp.Mul(*[SYMS[n] ** int(p) for n, p in zip(NAMES, m)])
                for m, c in zip(self.monos, self.coefs))
        return e if e != 0 else sp.Integer(0)

    def __str__(self):
        return str(self.expr)

    @property
    def n_terms(self):
        return len(self.monos)


class NotPolynomial(ValueError):
    """Evolved expression cannot be expressed as a polynomial in (t, x0, y0, vx, vy) (e.g. uses division)."""


def _expand(sr, consts):
    try:
        e = sp.expand(_to_sympy(sr._program.program, consts))
        poly = sp.Poly(e, *[SYMS[n] for n in NAMES])
    except (NotImplementedError, sp.PolynomialError) as err:
        raise NotPolynomial(str(err)) from err
    return [tuple(int(a) for a in m) for m in poly.monoms()]


def _lstsq(cols, Y):
    return np.linalg.lstsq(cols, Y, rcond=None)[0]


def to_model(sr, X, Y, est):
    """gplearn program -> expanded polynomial support -> linear least-squares coefficients.
    Raises NotPolynomial for expressions with division."""
    if any(getattr(n, "name", "") == "div" for n in sr._program.program):
        raise NotPolynomial("division")
    consts = refit_constants(sr, X, Y)
    monos = _expand(sr, consts)
    m = Model(monos, np.zeros(len(monos)), est)
    if monos:
        m.coefs = _lstsq(m._cols(X), Y)
    return m


def prune(model, X, Y, Xv, Yv, tol=0.05):
    """Backward elimination of monomials. A term is dropped if removing it (and refitting the
    rest on the fit data) raises validation RMSE by < ``tol`` (relative) -- or lowers it.
    Uses only the supplied data; no knowledge of any physical law."""
    monos = list(model.monos)

    def fit(ms):
        mm = Model(ms, np.zeros(len(ms)), model.est)
        mm.coefs = _lstsq(mm._cols(X), Y) if ms else np.zeros(0)
        return mm, _rmse(Yv, mm.predict_X(Xv))
    cur, cur_r = fit(monos)
    while len(monos) > 1:
        trials = [(fit([m for m in monos if m != d]), d) for d in monos]
        (best, best_r), drop = min(trials, key=lambda z: z[0][1])
        if best_r <= cur_r * (1 + tol) + 1e-9:
            monos, cur, cur_r = [m for m in monos if m != drop], best, best_r
        else:
            break
    return cur


def _rmse(y, yh):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yh)) ** 2)))


def complexity_of(model_or_sr):
    if isinstance(model_or_sr, Model):
        return dict(length=int(model_or_sr.n_terms), depth=0, n_terms=int(model_or_sr.n_terms))
    p = model_or_sr._program
    return dict(length=p.length_, depth=p.depth_)


# ----------------------------------------------------------------------------- candidate selection
def discover_select(tracks, target, seeds=(0, 1, 2), generations=30, pop=1000,
                    parsimonies=(0.002, 0.01), function_sets=(("add", "sub", "mul"),),
                    est=None, val_frac=0.25, split_seed=0, size_penalty=0.01, final_prune=True,
                    verbose=False):
    """Multi-seed / multi-config search with held-out-experiment selection.

    1. Training experiments are split into FIT and VALIDATION experiments (whole experiments).
    2. For every (seed, parsimony, function set) a GP is evolved on FIT only; its constants are
       re-fit, the expression expanded to a polynomial and pruned on VALIDATION.
    3. Candidates are ranked by validation RMSE * (1 + size_penalty * n_terms).
    4. The winning STRUCTURE is re-fitted (coefficients) on ALL training experiments.
    The test experiments are never seen. Returns (Model, table_of_candidates).
    """
    est = est or DEFAULT_EST
    ids = sorted(tracks)
    rng = np.random.default_rng(split_seed)
    nv = max(1, int(round(val_frac * len(ids))))
    val_ids = list(rng.choice(ids, nv, replace=False))
    fit = {k: tracks[k] for k in ids if k not in val_ids}
    val = {k: tracks[k] for k in val_ids}
    Xf, Yf = design(fit, target, est); Xv, Yv = design(val, target, est)
    Xa, Ya = design(tracks, target, est)
    cands = []
    for fs in function_sets:
        for par in parsimonies:
            for s in seeds:
                sr = discover(fit, target, generations, pop, s, par, fs, est)
                try:
                    m = to_model(sr, Xf, Yf, est)
                except NotPolynomial:
                    continue
                if not m.monos:
                    continue
                m = prune(m, Xf, Yf, Xv, Yv) if final_prune else m
                r = _rmse(Yv, m.predict_X(Xv))
                cands.append(dict(seed=s, parsimony=par, function_set="/".join(fs), val_rmse=r,
                                  n_terms=m.n_terms, score=r * (1 + size_penalty * m.n_terms),
                                  monos=m.monos, raw_expr=str(sr._program)))
                if verbose:
                    print(f"  seed={s} par={par} fs={fs} val_rmse={r:.4f} terms={m.n_terms}")
    if not cands:
        raise RuntimeError("no valid candidate expressions found")
    best = min(cands, key=lambda c: c["score"])
    final = Model(best["monos"], np.zeros(len(best["monos"])), est)
    final.coefs = _lstsq(final._cols(Xa), Ya)
    final.info = dict(selected={k: best[k] for k in ("seed", "parsimony", "function_set", "val_rmse", "n_terms")},
                      val_ids=val_ids, n_candidates=len(cands))
    return final, cands


# ----------------------------------------------------------------------------- anchored (definitional) refinement
# "y0" and "vy" (resp. "x0","vx") are DEFINED as the initial position and velocity. The anchored model
# writes  target = p0 + v*t + sum_j c_j * mono_j  with the two definitional terms fixed to coefficient 1
# and the remaining (free) monomials taken from the evolved expression. Nothing about gravity is assumed.
TIME_POWERS = (2, 3)
ANCHORS = {"y": ((0, 0, 1, 0, 0), (1, 0, 0, 0, 1), 2, 4), "x": ((0, 1, 0, 0, 0), (1, 0, 0, 1, 0), 1, 3)}


class AnchoredModel(Model):
    target: str = "y"
    refine_head: bool = True

    def __init__(self, monos, coefs, est, target, refine_head=True, info=None):
        super().__init__(list(monos), np.asarray(coefs, float), est, info or {})
        self.target, self.refine_head = target, refine_head

    def _base(self, X):
        _, _, i0, i1 = ANCHORS[self.target]
        return X[:, i0] + X[:, 0] * X[:, i1]

    def predict_X(self, X):
        return self._base(X) + (self._cols(X) @ self.coefs if self.monos else 0.0)

    def predict(self, tr):
        p = self.est(tr)
        if self.refine_head:
            p = self._refine(tr, p, tr[:min(self.est.k, len(tr))])
        return self.predict_X(np.array([_row(t, p) for t in tr[:, 0]]))

    def _refine(self, tr, p, seg):
        """Re-estimate this experiment's own initial position/velocity from ``seg`` (head frames) with the
        shared coefficients held fixed."""
        _, _, i0, i1 = ANCHORS[self.target]
        key0, key1 = NAMES[i0], NAMES[i1]
        col = 2 if self.target == "y" else 1

        def res(z):
            q = dict(p); q[key0], q[key1] = z
            return self.predict_X(np.array([_row(t, q) for t in seg[:, 0]])) - seg[:, col]
        z = least_squares(res, [p[key0], p[key1]], method="lm").x
        return dict(p, **{key0: float(z[0]), key1: float(z[1])})

    @property
    def expr(self):
        a0, a1, _, _ = ANCHORS[self.target]
        mono = lambda m: sp.Mul(*[SYMS[n] ** int(q) for n, q in zip(NAMES, m)])
        return mono(a0) + mono(a1) + sum((sp.Float(c, 6) * mono(m) for m, c in zip(self.monos, self.coefs)), sp.Integer(0))

    @property
    def n_terms(self):
        return len(self.monos) + 2


def fit_anchored(free_monos, tracks, target, est, iters=12, refine_head=True):
    """Alternating least squares: shared coefficients (linear) <-> per-experiment initial conditions
    (full training tracks). Initial conditions start from the head-window estimates."""
    _, _, i0, i1 = ANCHORS[target]
    col = 2 if target == "y" else 1
    P = {k: est(tr) for k, tr in tracks.items()}
    m = AnchoredModel(free_monos, np.zeros(len(free_monos)), est, target, refine_head)
    for _ in range(iters if free_monos else 0):
        X = np.vstack([np.array([_row(t, P[k]) for t in tr[:, 0]]) for k, tr in tracks.items()])
        Y = np.concatenate([tr[:, col] for tr in tracks.values()])
        m.coefs = _lstsq(m._cols(X), Y - m._base(X))
        for k, tr in tracks.items():
            def res(z, k=k, tr=tr):
                q = dict(P[k]); q[NAMES[i0]], q[NAMES[i1]] = z
                return m.predict_X(np.array([_row(t, q) for t in tr[:, 0]])) - tr[:, col]
            z = least_squares(res, [P[k][NAMES[i0]], P[k][NAMES[i1]]], method="lm").x
            P[k][NAMES[i0]], P[k][NAMES[i1]] = float(z[0]), float(z[1])
    if free_monos and not iters:
        pass
    return m


def _val_rmse(model, tracks, target):
    col = 2 if target == "y" else 1
    return float(np.sqrt(np.mean(np.concatenate([(model.predict(tr) - tr[:, col]) ** 2 for tr in tracks.values()]))))


def prune_anchored(free_monos, fit_tr, val_tr, target, est, tol=0.05):
    monos = [m for m in free_monos if m not in ANCHORS[target][:2]]
    cur = fit_anchored(monos, fit_tr, target, est); cur_r = _val_rmse(cur, val_tr, target)
    while monos:
        trials = []
        for d in monos:
            mm = fit_anchored([m for m in monos if m != d], fit_tr, target, est)
            trials.append((_val_rmse(mm, val_tr, target), d, mm))
        r, d, mm = min(trials, key=lambda z: z[0])
        if r <= cur_r * (1 + tol) + 1e-9:
            monos = [m for m in monos if m != d]; cur, cur_r = mm, r
        else:
            break
    return cur, cur_r


def time_power_library(powers=TIME_POWERS):
    """Generic smooth-motion candidate terms ``t^p`` (exponent tuples over (t, x0, y0, vx, vy))."""
    return [(int(p), 0, 0, 0, 0) for p in powers]


def discover_select_anchored(tracks, target, seeds=(0, 1, 2), generations=30, pop=1000,
                             parsimonies=(0.002, 0.01), function_sets=(("add", "sub", "mul"),),
                             est=None, val_frac=0.25, split_seed=0, size_penalty=0.01, verbose=False,
                             library_powers=TIME_POWERS):
    """Like ``discover_select`` but the GP support is converted to an anchored model whose per-experiment
    initial conditions are jointly refined. Validation uses whole held-out TRAINING experiments with
    head-window-only parameter inference. Test experiments are never used.

    Candidate support = GP-evolved monomials  U  generic time powers ``t^p`` (``library_powers``).
    Why the union: the anchored model fixes ``p0 + v*t`` and can only express what is in its free
    support. A short GP run frequently returns an expression whose expanded support contains no pure
    time term at all; the anchored model then has NO time-dependent correction and degenerates to
    straight-line motion (observed: held-out RMSE ~1.5 m on a parabola). The generic powers are a
    smooth-motion basis, not a physical law; the coefficients and which powers survive are decided by
    data on training experiments (backward elimination on held-out *training* experiments).
    Pass ``library_powers=()`` to use the GP support only."""
    est = est or RECOMMENDED_EST
    ids = sorted(tracks); rng = np.random.default_rng(split_seed)
    val_ids = list(rng.choice(ids, max(1, int(round(val_frac * len(ids)))), replace=False))
    fit = {k: tracks[k] for k in ids if k not in val_ids}; val = {k: tracks[k] for k in val_ids}
    Xf, Yf = design(fit, target, est)
    cands = []
    for fs in function_sets:
        for par in parsimonies:
            for s in seeds:
                sr = discover(fit, target, generations, pop, s, par, fs, est)
                try:
                    support = to_model(sr, Xf, Yf, est).monos
                except NotPolynomial:
                    support = []                       # GP expression unusable: fall back to the generic library
                support = list(support) + [q for q in time_power_library(library_powers) if q not in support]
                if not support:
                    continue
                m, r = prune_anchored(support, fit, val, target, est)
                cands.append(dict(seed=s, parsimony=par, function_set="/".join(fs), val_rmse=r, n_terms=m.n_terms,
                                  score=r * (1 + size_penalty * m.n_terms), monos=list(m.monos), raw_expr=str(sr._program)))
                if verbose:
                    print(f"  seed={s} par={par} val_rmse={r:.4f} terms={m.n_terms}: {m}")
    if not cands:
        raise RuntimeError("no valid candidate expressions found")
    best = min(cands, key=lambda c: c["score"])
    final = fit_anchored(best["monos"], tracks, target, est)
    final.info = dict(selected={k: best[k] for k in ("seed", "parsimony", "function_set", "val_rmse", "n_terms")},
                      val_ids=val_ids, n_candidates=len(cands),
                      library_powers=list(library_powers))
    return final, cands
