"""Application workflow layer: experiment library, discovery orchestration, validation, export.

UI-independent (no Streamlit import) so it can be tested and scripted.

Library layout (``root`` = workspace directory):
    root/experiments/<id>/meta.json   name, kind, source, calibration, tracking settings, notes
    root/experiments/<id>/track.csv   t, x, y   (metres, seconds; y up)
    root/experiments/<id>/video.<ext> original video (optional)
    root/runs/<run_id>.json           saved discovery runs

Scientific honesty rules enforced here:
  * ``source`` is always recorded ("synthetic" vs "uploaded") so the UI can label it.
  * Held-out (test) experiments are removed BEFORE any fitting; they are used only for scoring.
  * The unconstrained model is the genuine discovery result. The anchored model is optional and
    flagged ``imposed_structure=True`` (two terms - initial position + initial velocity * t - are
    fixed by definition, only the remaining terms are evolved).
  * Any physical interpretation (e.g. implied acceleration) is computed from the DISCOVERED
    expression, never from ground truth.
"""
import json
import re
import shutil
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

from . import discovery as D
from . import evaluation as E

MIN_FRAMES = 12            # >= RECOMMENDED_EST.k (10) + a little forecast window
MIN_EXPERIMENTS = 4        # >= 2 train-fit + 1 train-validation + 1 held-out test


class WorkflowError(ValueError):
    """User-facing problem (too few experiments, bad data, ...)."""


# ============================================================================ library
def slugify(name):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_")
    return s[:48] or "experiment"


class Library:
    def __init__(self, root):
        self.root = Path(root)
        self.exp_dir = self.root / "experiments"
        self.run_dir = self.root / "runs"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    # -- experiments
    def _unique_id(self, name):
        base, i = slugify(name), 1
        eid = base
        while (self.exp_dir / eid).exists():
            i += 1
            eid = f"{base}_{i}"
        return eid

    def save_experiment(self, name, data, kind="free_fall", source="uploaded", meta=None,
                        video_path=None, exp_id=None):
        data = np.asarray(data, float)
        if data.ndim != 2 or data.shape[1] != 3 or len(data) < 3:
            raise WorkflowError("track must be an (n, 3) array of [t, x, y]")
        if not np.all(np.isfinite(data)):
            raise WorkflowError("track contains NaN/inf values")
        eid = exp_id or self._unique_id(name)
        d = self.exp_dir / eid
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data, columns=["t", "x", "y"]).to_csv(d / "track.csv", index=False)
        video_file = None
        if video_path and Path(video_path).exists():
            video_file = "video" + Path(video_path).suffix.lower()
            shutil.copyfile(video_path, d / video_file)
        m = dict(id=eid, name=str(name), kind=kind, source=source, n_points=int(len(data)),
                 duration_s=float(data[-1, 0] - data[0, 0]), video=video_file,
                 created=datetime.now().isoformat(timespec="seconds"))
        m.update(meta or {})
        (d / "meta.json").write_text(json.dumps(m, indent=1, default=_jsonable))
        return eid

    def list_experiments(self):
        out = []
        for d in sorted(self.exp_dir.iterdir()):
            f = d / "meta.json"
            if f.exists() and (d / "track.csv").exists():
                try:
                    out.append(json.loads(f.read_text()))
                except json.JSONDecodeError:
                    continue
        return out

    def meta(self, eid):
        f = self.exp_dir / eid / "meta.json"
        if not f.exists():
            raise WorkflowError(f"Unknown experiment {eid!r} (no metadata at {f})")
        try:
            return json.loads(f.read_text())
        except json.JSONDecodeError as e:
            raise WorkflowError(f"Corrupt metadata for experiment {eid!r}: {e}") from e

    def load_track(self, eid):
        f = self.exp_dir / eid / "track.csv"
        if not f.exists():
            raise WorkflowError(f"Unknown experiment {eid!r}")
        return pd.read_csv(f)[["t", "x", "y"]].to_numpy(float)

    def video_path(self, eid):
        v = self.meta(eid).get("video")
        p = self.exp_dir / eid / v if v else None
        return p if p and p.exists() else None

    def delete_experiment(self, eid):
        shutil.rmtree(self.exp_dir / eid, ignore_errors=True)

    def update_meta(self, eid, **kw):
        m = self.meta(eid)
        m.update(kw)
        (self.exp_dir / eid / "meta.json").write_text(json.dumps(m, indent=1, default=_jsonable))

    def import_synthetic(self, data_dir, track_fn):
        """Track the bundled synthetic videos listed in ``<data_dir>/metadata/manifest.json`` and store them.

        The ground-truth file is never read here. ``track_fn(video, fps, px_per_m, origin)`` -> (n,3).
        Already imported experiments are skipped. Returns the ids added.
        """
        from . import synth
        man = synth.load_metadata(Path(data_dir) / "metadata" / synth.MANIFEST_NAME)
        added = []
        have = {m["id"] for m in self.list_experiments()}
        for m in man:
            if m["id"] in have:
                continue
            kind = "projectile" if "projectile" in Path(m["video"]).stem else "free_fall"
            tr = track_fn(m["video"], m["fps"], m["px_per_m"], tuple(m["origin_px"]))
            self.save_experiment(m["id"], tr, kind=kind, source="synthetic", exp_id=m["id"], video_path=m["video"],
                                 meta=dict(fps=m["fps"], px_per_m=m["px_per_m"], origin_px=m["origin_px"],
                                           notes="Bundled synthetic video (rendered red ball, ideal g=9.81 m/s^2 "
                                                 "plus optional pixel noise)."))
            added.append(m["id"])
        return added

    # -- runs
    def save_run(self, result):
        rid = result["run_id"]
        if (self.run_dir / f"{rid}.json").exists():           # same-second runs must not overwrite each other
            n = 2
            while (self.run_dir / f"{rid}_{n}.json").exists():
                n += 1
            rid = result["run_id"] = f"{rid}_{n}"
        (self.run_dir / f"{rid}.json").write_text(json.dumps(result, indent=1, default=_jsonable))
        return rid

    def list_runs(self):
        out = []
        for f in sorted(self.run_dir.glob("*.json"), reverse=True):
            try:
                r = json.loads(f.read_text())
                out.append(dict(run_id=r["run_id"], created=r["created"], n_train=len(r["train_ids"]),
                                n_test=len(r["test_ids"]), anchored=r["config"]["anchored"]))
            except (json.JSONDecodeError, KeyError):
                continue
        return out

    def load_run(self, rid):
        return json.loads((self.run_dir / f"{rid}.json").read_text())


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


# ============================================================================ discovery
@dataclass
class DiscoveryConfig:
    seeds: tuple = (0, 1, 2)
    generations: int = 30
    pop: int = 1000
    parsimonies: tuple = (0.002, 0.01)
    function_set: tuple = ("add", "sub", "mul")
    size_penalty: float = 0.01
    estimator: str = "poly_head"          # "poly_head" (recommended) or "linear_head"
    head_frames: int = 10
    anchored: bool = False                # OPTIONAL physics-informed refinement
    targets: tuple = ("y", "x")
    test_ids: tuple = ()                  # empty -> chosen automatically
    test_fraction: float = 0.25
    split_seed: int = 1

    PRESETS = {
        "Quick (seconds-minutes)": dict(seeds=(0,), generations=8, pop=400, parsimonies=(0.01,)),
        "Standard": dict(seeds=(0, 1), generations=20, pop=800, parsimonies=(0.002, 0.01)),
        "Thorough (slow)": dict(seeds=(0, 1, 2), generations=30, pop=1000, parsimonies=(0.002, 0.01)),
    }

    def estimator_obj(self):
        return D.ParamEstimator(self.head_frames, self.estimator, 2) if self.estimator == "poly_head" \
            else D.ParamEstimator(self.head_frames, "linear_head")


def choose_split(ids, test_ids=(), test_fraction=0.25, seed=1):
    ids = sorted(ids)
    if len(ids) < MIN_EXPERIMENTS:
        raise WorkflowError(f"Equation discovery needs at least {MIN_EXPERIMENTS} experiments "
                            f"(train/validation/held-out test); the selection has {len(ids)}. "
                            "Add more experiments in the Experiment Lab or load the synthetic set.")
    if test_ids:
        unknown = set(test_ids) - set(ids)
        if unknown:
            raise WorkflowError(f"Held-out ids not in selection: {sorted(unknown)}")
        test = sorted(test_ids)
    else:
        rng = np.random.default_rng(seed)
        n_test = max(1, int(round(test_fraction * len(ids))))
        test = sorted(rng.choice(ids, n_test, replace=False).tolist())
    train = [i for i in ids if i not in test]
    if len(train) < 3:
        raise WorkflowError(f"Only {len(train)} training experiments remain after holding out {len(test)}; "
                            "need at least 3. Hold out fewer experiments.")
    return train, test


def _col(target):
    return 2 if target == "y" else 1


def model_record(model, target, kind, est, tracks, train_ids, test_ids):
    """Serialisable description + predictions + metrics for one fitted model."""
    expr = model.expr
    col = _col(target)
    preds, rows = {}, []
    for split, ids in (("train", train_ids), ("held-out test", test_ids)):
        for e in ids:
            tr = tracks[e]
            yh = np.asarray(D.predict(model, tr, est), float)
            preds[e] = dict(t=tr[:, 0].tolist(), observed=tr[:, col].tolist(), predicted=yh.tolist())
            fm = E.forecast_metrics(tr, col, yh, est.k)["forecast"]
            rows.append(dict(split=split, exp=e, **E.metrics(tr[:, col], yh),
                             forecast_RMSE=fm["RMSE"] if fm else float("nan")))
    per = pd.DataFrame(rows)
    summary = {s: per[per.split == s][["MAE", "RMSE", "R2", "forecast_RMSE"]].mean(numeric_only=True).to_dict()
               for s in per.split.unique()}
    try:
        poly = sp.Poly(expr, *D.SYMS.values()) if expr != 0 else None
        coefs = {("*".join(f"{n}^{p}" if p > 1 else n for n, p in zip(D.NAMES, mono) if p) or "1"): float(c)
                 for mono, c in poly.terms()} if poly is not None else {}
    except sp.PolynomialError:
        coefs = {}
    out = dict(target=target, kind=kind, imposed_structure=(kind == "anchored"),
               expression=str(expr), latex=sp.latex(expr), coefficients=coefs,
               n_terms=int(model.n_terms), per_experiment=rows, summary=summary, predictions=preds,
               selection=getattr(model, "info", {}).get("selected", {}))
    out["interpretation"] = interpret(target, coefs)
    return out


def interpret(target, coefs):
    """Physical reading of the DISCOVERED coefficients (no ground truth involved)."""
    if target != "y":
        return dict(note="Horizontal motion: a term vx*t with coefficient ~1 means constant horizontal velocity; "
                         "a t^2 term would indicate horizontal acceleration.")
    c2 = coefs.get("t^2")
    if c2 is None:
        return dict(note="No t^2 term was retained, so no constant acceleration is implied by this expression.")
    return dict(t2_coefficient=c2, implied_acceleration=2 * c2,
                note="For y = y0 + vy*t + c*t^2 the implied constant acceleration is 2c. "
                     "This is derived from the discovered coefficient and the tracker's calibration; "
                     "an error in px-per-metre scales it directly.")


def run_discovery(lib_tracks, cfg, progress=None):
    """Run the full discovery on {exp_id: (n,3) array}. Returns a JSON-serialisable result dict.

    ``progress(fraction, message)`` is optional. Held-out experiments never reach any fitting function.
    """
    ids = sorted(lib_tracks)
    for e, tr in lib_tracks.items():
        if len(tr) < MIN_FRAMES:
            raise WorkflowError(f"Experiment {e!r} has only {len(tr)} tracked points; need >= {MIN_FRAMES}.")
        if np.any(np.diff(tr[:, 0]) <= 0):
            raise WorkflowError(f"Experiment {e!r} has non-increasing timestamps.")
    train_ids, test_ids = choose_split(ids, cfg.test_ids, cfg.test_fraction, cfg.split_seed)
    train = {k: lib_tracks[k] for k in train_ids}
    est = cfg.estimator_obj()
    if min(len(t) for t in lib_tracks.values()) < est.k:
        raise WorkflowError(f"head_frames={est.k} exceeds the shortest track.")
    kw = dict(seeds=tuple(cfg.seeds), generations=cfg.generations, pop=cfg.pop, parsimonies=tuple(cfg.parsimonies),
              function_sets=(tuple(cfg.function_set),), est=est, size_penalty=cfg.size_penalty)
    jobs = [(t, "unconstrained") for t in cfg.targets] + ([(t, "anchored") for t in cfg.targets] if cfg.anchored else [])
    t0, models, cands, records = time.time(), {}, {}, []
    for j, (tgt, kind) in enumerate(jobs):
        if progress:
            progress(j / len(jobs), f"Evolving {kind} model for {tgt}(t) ...")
        fn = D.discover_select_anchored if kind == "anchored" else D.discover_select
        try:
            m, c = fn(train, tgt, **kw)
        except RuntimeError as err:
            raise WorkflowError(f"No valid candidate expression for {tgt} ({kind}): {err}. "
                                "Try more generations, a larger population or more experiments.") from err
        models[(tgt, kind)] = m
        cands[f"{tgt}/{kind}"] = [dict(c_, monos=[list(x) for x in c_["monos"]]) for c_ in c]
        records.append(model_record(m, tgt, kind, est, lib_tracks, train_ids, test_ids))
    if progress:
        progress(1.0, "Done")
    created = datetime.now()
    return dict(run_id=created.strftime("run_%Y%m%d_%H%M%S"), created=created.isoformat(timespec="seconds"),
                config=dict(asdict(cfg), seeds=list(cfg.seeds), parsimonies=list(cfg.parsimonies),
                            function_set=list(cfg.function_set), targets=list(cfg.targets),
                            test_ids=list(test_ids), estimator_repr=repr(est)),
                train_ids=train_ids, test_ids=test_ids, models=records, candidates=cands,
                runtime_s=round(time.time() - t0, 1), _models=models)


def strip_models(result):
    """Drop non-serialisable live model objects before saving."""
    return {k: v for k, v in result.items() if k != "_models"}


# ============================================================================ validation helpers
def noise_sensitivity(model, tracks, target, est, levels_m=(0.0, 0.01, 0.02, 0.05), repeats=5, seed=0):
    """Test-time robustness: add Gaussian noise (metres) to HELD-OUT tracks and re-score the fixed model.

    The model is NOT retrained, so this measures sensitivity of prediction/parameter-estimation to
    measurement noise, not of discovery itself. Returns a DataFrame (noise_m, RMSE_mean, RMSE_std).
    """
    rng = np.random.default_rng(seed)
    col = _col(target)
    rows = []
    for s in levels_m:
        r = []
        for _ in range(repeats if s > 0 else 1):
            errs = []
            for tr in tracks.values():
                noisy = tr.copy()
                noisy[:, 1:] += rng.normal(0, s, noisy[:, 1:].shape)
                errs.append((D.predict(model, noisy, est) - tr[:, col]) ** 2)   # error vs the clean observation
            r.append(float(np.sqrt(np.mean(np.concatenate(errs)))))
        rows.append(dict(noise_m=s, RMSE_mean=float(np.mean(r)), RMSE_std=float(np.std(r))))
    return pd.DataFrame(rows)


def results_tables(result):
    """Flat DataFrames for export: models summary, per-experiment metrics, coefficients."""
    models, per, coef = [], [], []
    for m in result["models"]:
        row = dict(target=m["target"], approach=m["kind"], imposed_structure=m["imposed_structure"],
                   expression=m["expression"], n_terms=m["n_terms"])
        for s, v in m["summary"].items():
            for k, x in v.items():
                row[f"{s}:{k}"] = x
        models.append(row)
        per += [dict(target=m["target"], approach=m["kind"], **r) for r in m["per_experiment"]]
        coef += [dict(target=m["target"], approach=m["kind"], term=k, coefficient=v) for k, v in m["coefficients"].items()]
    return pd.DataFrame(models), pd.DataFrame(per), pd.DataFrame(coef)


def export_bundle(result, path):
    """Write run JSON + CSV tables into a zip at ``path``."""
    import io
    import zipfile
    m, p, c = results_tables(result)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("run.json", json.dumps(strip_models(result), indent=1, default=_jsonable))
        for name, df in (("models.csv", m), ("per_experiment_metrics.csv", p), ("coefficients.csv", c)):
            z.writestr(name, df.to_csv(index=False))
    return path
