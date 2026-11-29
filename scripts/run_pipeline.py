"""Main experimental pipeline: synthetic videos -> tracking -> shared symbolic regression -> held-out evaluation.

    python scripts/run_pipeline.py                 # full run, writes data/ and reports/ in the project
    python scripts/run_pipeline.py --quick         # tiny GP (smoke test, minutes -> seconds)
    python scripts/run_pipeline.py --data-dir D --reports-dir R   # write elsewhere (used by tests)

Two models are fitted on the SAME training experiments and scored on the SAME held-out experiments:
  baseline : original recipe (linear head estimator, raw gplearn expression)
  improved : poly-head estimator + multi-seed GP + constant refit + validation-based pruning + joint
             refinement of per-experiment initial conditions (discovery.discover_select_anchored)
Ground truth is read only AFTER fitting, for scoring (the 'evaluation_only' block of discovered.json).
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src import synth, vision, discovery as D, evaluation as E

FULL = dict(seeds=(0, 1, 2), generations=30, pop=1000, parsimonies=(0.002, 0.01))
QUICK = dict(seeds=(0,), generations=6, pop=300, parsimonies=(0.01,))


def split_ids(gt, seed=1):
    """Whole experiments held out: 2 projectile + 2 free-fall (kind labels used only to stratify the split)."""
    rng = np.random.default_rng(seed)
    pj = [m["id"] for m in gt if m["kind"] == "projectile"]; ff = [m["id"] for m in gt if m["kind"] == "free_fall"]
    rng.shuffle(pj); rng.shuffle(ff)
    return pj[:2] + ff[:2]


def score(model, grp, gt, target, est, split, label):
    col = 2 if target == "y" else 1; rows = []
    for e, tr in grp.items():
        yh = D.predict(model, tr, est); fm = E.forecast_metrics(tr, col, yh, est.k)["forecast"]
        rows.append(dict(model=label, target=target, split=split, exp=e, kind=gt[e]["kind"], noise_px=gt[e]["noise_px"],
                         **E.metrics(tr[:, col], yh), forecast_RMSE=fm["RMSE"] if fm else float("nan")))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0, help="seed of the synthetic data generator")
    ap.add_argument("--data-dir", default=str(ROOT / "data")); ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    a = ap.parse_args(argv)
    data, rep = Path(a.data_dir), Path(a.reports_dir); rep.mkdir(parents=True, exist_ok=True)
    cfg = QUICK if a.quick else FULL

    # 1. data -----------------------------------------------------------------------------------
    synth.generate(out=data / "synthetic", n=a.n, seed=a.seed)
    manifest = synth.load_metadata(data / "metadata" / synth.MANIFEST_NAME)          # NO ground truth
    tracks = {m["id"]: vision.track(m["video"], fps=m["fps"], px_per_m=m["px_per_m"], origin=tuple(m["origin_px"])) for m in manifest}
    gt_list = synth.load_metadata(data / "metadata" / synth.GT_NAME); gt = {m["id"]: m for m in gt_list}   # scoring only
    test_ids = split_ids(gt_list)
    train = {k: v for k, v in tracks.items() if k not in test_ids}; test = {k: tracks[k] for k in test_ids}

    # 2. fit ------------------------------------------------------------------------------------
    base_est, est = D.DEFAULT_EST, D.RECOMMENDED_EST
    out = {"test_ids": test_ids, "config": dict(cfg, seeds=list(cfg["seeds"]), parsimonies=list(cfg["parsimonies"]), data_seed=a.seed,
                                                   estimator=repr(est), baseline_estimator=repr(base_est))}
    rows, base_rows = [], []
    for tgt in ("y", "x"):
        sr = D.discover(train, tgt, generations=cfg["generations"] if a.quick else 40, pop=cfg["pop"] if a.quick else 1500, est=base_est)
        out["baseline_" + tgt] = str(sr._program); out["baseline_" + tgt + "_complexity"] = E.complexity(sr)
        for name, grp in (("train", train), ("TEST (unseen)", test)):
            base_rows += score(sr, grp, gt, tgt, base_est, name, "baseline")
        m, cands = D.discover_select_anchored(train, tgt, est=est, **cfg)
        out[tgt] = str(m); out[tgt + "_complexity"] = E.complexity(m); out[tgt + "_selection"] = m.info
        for name, grp in (("train", train), ("TEST (unseen)", test)):
            rows += score(m, grp, gt, tgt, est, name, "improved")
        out["_cands_" + tgt] = [dict(c, monos=[list(x) for x in c["monos"]]) for c in cands]
        if tgt == "y": ym = m
    pd.DataFrame(rows).drop(columns="model").to_csv(rep / "results.csv", index=False)
    pd.DataFrame(base_rows).drop(columns="model").to_csv(rep / "results_baseline.csv", index=False)
    cands = {k: out.pop(k) for k in list(out) if k.startswith("_cands_")}
    json.dump(cands, open(rep / "candidates.json", "w"), indent=1)

    # 3. evaluation-only diagnostics (after fitting) --------------------------------------------
    cr = E.coefficient_report(ym.expr)
    g_hat = [-2 * np.polyfit(t[:, 0], t[:, 2], 2)[0] for t in tracks.values()]
    out["evaluation_only"] = dict(
        true_t2_coefficient=-0.5 * synth.G, discovered_y_coefficients=cr,
        discovered_t2_relative_error=abs(cr.get("t**2", np.nan) / (-0.5 * synth.G) - 1) if "t**2" in cr else None,
        spurious_higher_order_terms=[k for k in cr if k.startswith(("t**3", "t**4"))],
        mean_g_implied_by_tracked_y=float(np.mean(g_hat)), true_g=synth.G,
        note="Ground truth used only to score; a recovered coefficient close to -g/2 on a small sample does not by itself prove a law was discovered.")
    json.dump(out, open(rep / "discovered.json", "w"), indent=1)

    df = pd.DataFrame(rows); bdf = pd.DataFrame(base_rows)
    print(json.dumps({k: v for k, v in out.items() if k in ("test_ids", "y", "x", "baseline_y", "baseline_x", "evaluation_only")}, indent=1, default=str))
    both = pd.concat([bdf, df]); print(both.groupby(["target", "model", "split"])[["MAE", "RMSE", "R2", "forecast_RMSE"]].mean().round(4))
    return out


if __name__ == "__main__":
    main()
