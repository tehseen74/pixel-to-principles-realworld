"""Controlled comparison of discovery settings on the main dataset (same train/test split as the pipeline).

Ground truth is used ONLY to score outcomes (coefficient of t^2, spurious terms); never in fitting.
Sections (run any subset; results are appended section-by-section so a long run can be resumed):
  0 estimator accuracy vs ground truth     A estimator x seed (original GP settings)
  B GP hyper-parameters / function set      C multi-seed selection (free polynomial, validation-pruned)
  D multi-seed selection + anchored joint refinement
Usage:  python scripts/discovery_study.py --sections 0,A [--seeds 3]
Outputs: reports/study/<section>.csv  and  reports/discovery_study.csv (merge of all sections present)."""
import sys, time, argparse, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src import synth, vision, discovery as D, evaluation as E

ap = argparse.ArgumentParser(); ap.add_argument("--sections", default="0,A,B,C,D"); ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
OUT = ROOT / "reports" / "study"; OUT.mkdir(parents=True, exist_ok=True)
meta = synth.load_metadata(ROOT / "data/metadata/ground_truth_EVALUATION_ONLY.json"); gt = {m["id"]: m for m in meta}
tracks = {m["id"]: vision.track(m["video"]) for m in meta}
rng = np.random.default_rng(1)
pj = [m["id"] for m in meta if m["kind"] == "projectile"]; ff = [m["id"] for m in meta if m["kind"] == "free_fall"]
rng.shuffle(pj); rng.shuffle(ff); test_ids = pj[:2] + ff[:2]
train = {k: v for k, v in tracks.items() if k not in test_ids}; test = {k: tracks[k] for k in test_ids}
SEEDS = range(a.seeds)
REC = D.RECOMMENDED_EST


def record(rows, tag, target, est, model, sr=None, secs=0.0, seed=None, **cfg):
    col = 2 if target == "y" else 1
    r = dict(config=tag, target=target, seed=seed, est=repr(est), secs=round(secs, 1), raw=str(sr._program) if sr is not None else "", **cfg)
    r["test_RMSE_raw_gplearn"] = float(np.mean([E.metrics(tr[:, col], D.predict(sr, tr, est))["RMSE"] for tr in test.values()])) if sr is not None else np.nan
    if isinstance(model, D.Model):
        m = model
    else:
        try:
            m = D.to_model(model, *D.design(train, target, est), est)       # constants re-fit + polynomial expansion
        except D.NotPolynomial:
            rows.append(dict(r, poly="(not a polynomial: uses division)")); return
    cr = E.coefficient_report(m.expr) if m.monos else {}
    r.update(poly=str(m), n_terms=m.n_terms, coef_t2=cr.get("t**2"), has_t3=any(k.startswith(("t**3", "t**4")) for k in cr),
             test_forecast_RMSE=float(np.mean([E.forecast_metrics(tr, col, m.predict(tr), est.k)["forecast"]["RMSE"] for tr in test.values()])))
    rows.append(r)


def sec0():
    ests = [D.ParamEstimator(6, "linear_head")] + [D.ParamEstimator(k, "poly_head", 2) for k in (8, 10, 12, 15)] + [D.ParamEstimator(k, "poly_head", 3) for k in (10, 15)]
    rows = []
    for est in ests:
        errs = [E.param_errors(est(tr), gt[e]) for e, tr in tracks.items()]
        rows.append(dict(est=repr(est), **{f"MAE_{k}": float(np.mean([x[k] for x in errs])) for k in ("x0", "y0", "vx", "vy")}))
    pd.DataFrame(rows).to_csv(ROOT / "reports/param_estimator_accuracy.csv", index=False); return None


def secA():
    rows = []
    for est in (D.ParamEstimator(6, "linear_head"), REC):
        for s in SEEDS:
            t0 = time.time(); sr = D.discover(train, "y", seed=s, est=est)
            record(rows, "A:original GP settings (pop1500,gen40,add/sub/mul)", "y", est, sr, sr, time.time() - t0, s)
    return rows


def secB():
    rows = []
    variants = {"B:parsimony=0.0005": dict(parsimony=0.0005), "B:parsimony=0.01": dict(parsimony=0.01), "B:parsimony=0.05": dict(parsimony=0.05),
                "B:pop500,gen20": dict(pop=500, generations=20), "B:pop2500,gen50": dict(pop=2500, generations=50),
                "B:function_set+div": dict(function_set=("add", "sub", "mul", "div"))}
    for tag, kw in variants.items():
        for s in SEEDS:
            t0 = time.time(); sr = D.discover(train, "y", seed=s, est=REC, **kw); record(rows, tag, "y", REC, sr, sr, time.time() - t0, s)
    return rows


def _select(fn, tag, targets):
    rows = []
    for tgt in targets:
        for s in SEEDS:
            t0 = time.time(); kw = {} if tgt == "y" else dict(generations=15, pop=500)
            m, c = fn(train, tgt, seeds=(10 * s, 10 * s + 1, 10 * s + 2), est=REC, split_seed=s, **kw)
            record(rows, f"{tag} [{tgt}]", tgt, REC, m, None, time.time() - t0, s, n_candidates=len(c))
    return rows


def secC(): return _select(D.discover_select, "C:multi-seed select (free polynomial)", ("y", "x"))
def secD(): return _select(D.discover_select_anchored, "D:multi-seed select + anchored joint refinement", ("y", "x"))


for sec in a.sections.split(","):
    t0 = time.time(); rows = {"0": sec0, "A": secA, "B": secB, "C": secC, "D": secD}[sec]()
    if rows is not None: pd.DataFrame(rows).to_csv(OUT / f"{sec}.csv", index=False)
    print(f"section {sec} done in {time.time() - t0:.0f}s", flush=True)
parts = [pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "*.csv")))]
if parts:
    df = pd.concat(parts); df.to_csv(ROOT / "reports/discovery_study.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(df[["config", "seed", "n_terms", "coef_t2", "has_t3", "test_forecast_RMSE", "poly"]].round(4).to_string())
