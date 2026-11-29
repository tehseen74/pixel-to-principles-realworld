import numpy as np


def metrics(y, yh):
    r = np.asarray(y) - np.asarray(yh)
    ss = ((y - np.mean(y)) ** 2).sum()
    return dict(MAE=float(np.abs(r).mean()), RMSE=float(np.sqrt((r ** 2).mean())),
                R2=float(1 - (r ** 2).sum() / ss) if ss > 0 else float("nan"))


def complexity(sr):
    """Complexity of a gplearn regressor or a discovery.Model."""
    if hasattr(sr, "monos"):
        return dict(length=len(sr.monos), depth=0, n_terms=len(sr.monos))
    p = sr._program
    return dict(length=p.length_, depth=p.depth_)


def forecast_metrics(tr, col, yhat, k_head):
    """Split an experiment's metrics into the head window (frames used to estimate the
    experiment's parameters) and the forecast window (frames after it)."""
    y = tr[:, col]
    out = dict(head=metrics(y[:k_head], yhat[:k_head]))
    out["forecast"] = metrics(y[k_head:], yhat[k_head:]) if len(y) > k_head else None
    return out


def param_errors(est, gt):
    """Evaluation-only: error of estimated experiment parameters vs. ground truth."""
    return {k: abs(est[k] - gt[k]) for k in ("x0", "y0", "vx", "vy")}


def coefficient_report(expr, tol=1e-6):
    """Evaluation-only: dict of term string -> coefficient for a sympy polynomial expression."""
    import sympy as sp
    names = sp.symbols("t x0 y0 vx vy")
    if expr == 0:
        return {}
    out = {}
    for mono, c in sp.Poly(expr, *names).terms():
        if abs(float(c)) > tol:
            term = "*".join(f"{n}**{p}" if p > 1 else str(n) for n, p in zip(names, mono) if p) or "1"
            out[term] = float(c)
    return out
