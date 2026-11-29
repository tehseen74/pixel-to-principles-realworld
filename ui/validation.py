"""Scientific Validation: observed vs predicted, train/test metrics, noise sensitivity, limitations."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import workflow as W
from src import evaluation as E
from .common import STRETCH, INK, KIND_COLOUR, get_lib, goto, badge, page_header, pretty_latex

MIN_STD_FOR_R2 = 0.05      # m: below this R^2 is dominated by noise and is not reported


def _select_run(lib):
    live = st.session_state.get("run")
    saved = lib.list_runs()
    opts = {}
    if live:
        opts[f"● Current session · {live['run_id']}"] = ("live", live["run_id"])
    for r in saved:
        if not live or r["run_id"] != live["run_id"]:
            opts[f"{r['run_id']} · {r['n_train']} train / {r['n_test']} test" + (" · anchored" if r["anchored"] else "")] = ("disk", r["run_id"])
    if not opts:
        return None
    k = st.selectbox("Discovery run", list(opts))
    kind, rid = opts[k]
    return live if kind == "live" else lib.load_run(rid)


def metrics_table(m):
    rows = []
    for r in m["per_experiment"]:
        p = m["predictions"][r["exp"]]
        std = float(np.std(p["observed"]))
        rows.append({**r, "R2": r["R2"] if std >= MIN_STD_FOR_R2 else np.nan, "obs_std": std})
    return pd.DataFrame(rows)


def render():
    page_header("Scientific Validation", "Observed vs predicted on training and held-out experiments.")
    lib = get_lib()
    res = _select_run(lib)
    if res is None:
        st.info("No discovery run yet. Run **Equation Discovery** first.")
        st.button("Go to Equation Discovery →", on_click=goto, args=("Equation Discovery",)); return
    models = res["models"]
    c1, c2 = st.columns(2)
    tgt = c1.selectbox("Target", res["config"]["targets"])
    ms = [m for m in models if m["target"] == tgt]
    kind = c2.selectbox("Approach", [m["kind"] for m in ms])
    m = next(x for x in ms if x["kind"] == kind)
    st.markdown(badge(kind), unsafe_allow_html=True)
    st.latex(f"{tgt}(t) = " + pretty_latex(m["latex"]))

    df = metrics_table(m)
    exp_ids = list(m["predictions"])
    held = set(res["test_ids"])
    pick = st.selectbox("Experiment", exp_ids, format_func=lambda e: f"{e} · {'HELD-OUT TEST' if e in held else 'train'}")
    p = m["predictions"][pick]
    f = go.Figure()
    f.add_trace(go.Scatter(x=p["t"], y=p["observed"], mode="markers", name="observed (tracked)",
                           marker=dict(color=INK, size=7)))
    f.add_trace(go.Scatter(x=p["t"], y=p["predicted"], mode="lines", name=f"predicted ({kind})",
                           line=dict(color=KIND_COLOUR[kind], width=3)))
    k = res["config"].get("head_frames", 10)
    f.add_vrect(x0=p["t"][0], x1=p["t"][min(k, len(p["t"])) - 1], fillcolor="#F59E0B", opacity=.10, line_width=0,
                annotation_text="frames used to estimate this experiment's initial conditions", annotation_position="top left")
    f.update_layout(title=f"{pick}: {tgt}(t) observed vs predicted", xaxis_title="t (s)", yaxis_title=f"{tgt} (m)", height=400)
    st.plotly_chart(f, **STRETCH)
    resid = np.array(p["observed"]) - np.array(p["predicted"])
    fr = go.Figure(go.Scatter(x=p["t"], y=resid, mode="markers+lines", line=dict(color="#8A97A6"), marker=dict(color=INK, size=5)))
    fr.update_layout(title="Residual (observed − predicted)", xaxis_title="t (s)", yaxis_title="m", height=240)
    st.plotly_chart(fr, **STRETCH)
    st.caption("The shaded window is the head of the track, used to estimate this experiment's initial conditions; "
               "predictions there are not independent. Judge held-out experiments mainly on the rest of the curve "
               "(the 'forecast_RMSE' column).")

    st.markdown("#### Training vs held-out performance")
    agg = df.groupby("split")[["MAE", "RMSE", "R2", "forecast_RMSE"]].mean(numeric_only=True).round(4)
    st.dataframe(agg, **STRETCH)
    bar = px.bar(df, x="exp", y="RMSE", color="split", color_discrete_map={"train": "#8A97A6", "held-out test": KIND_COLOUR[kind]},
                 title="RMSE per experiment (m)")
    bar.update_layout(height=320)
    st.plotly_chart(bar, **STRETCH)
    with st.expander("Per-experiment metrics"):
        st.dataframe(df.drop(columns=["obs_std"]).round(5), hide_index=True, **STRETCH)
        st.caption(f"R² is shown only where the observed quantity varies by at least {MIN_STD_FOR_R2} m (std); "
                   "otherwise it is dominated by noise (e.g. x(t) in vertical free fall).")

    st.markdown("#### Noise sensitivity (test-time)")
    live = res.get("_models", {}).get((tgt, kind))
    tracks = st.session_state.get("run_tracks")
    if live is None or not tracks:
        st.info("Noise sensitivity needs the fitted model object, which is only available in the session that ran the "
                "discovery. Re-run discovery to enable it.")
    else:
        st.caption("Gaussian noise is added to the HELD-OUT tracks and the FIXED model re-predicts (including re-estimating "
                   "initial conditions). The model is not retrained.")
        if st.button("Run noise sensitivity on held-out experiments"):
            est = W.DiscoveryConfig(estimator=res["config"]["estimator"], head_frames=res["config"]["head_frames"]).estimator_obj()
            ns = W.noise_sensitivity(live, {e: tracks[e] for e in res["test_ids"]}, tgt, est)
            fn = px.line(ns, x="noise_m", y="RMSE_mean", error_y="RMSE_std", markers=True,
                         title="Held-out RMSE vs added position noise",
                         labels=dict(noise_m="added noise σ (m)", RMSE_mean="RMSE (m)"))
            fn.update_traces(line_color=KIND_COLOUR[kind])
            st.plotly_chart(fn, **STRETCH)

    st.markdown("#### Scientific limitations")
    st.markdown(
        f"- Held-out evaluation covers **{len(res['test_ids'])} experiments**; small test sets give noisy estimates.\n"
        "- Agreement with observations shows the expression *describes* the motion in this regime, not that a physical law "
        "has been proven. Extrapolation is untested.\n"
        "- Implied physical constants inherit the calibration (px/m) and timestamp accuracy.\n"
        + ("- **Anchored model:** part of the structure is imposed, so its accuracy is not evidence of unconstrained discovery.\n"
           if kind == "anchored" else
           "- Unconstrained models can retain spurious terms; inspect coefficient sizes and term count.\n"))
    st.download_button("⬇ Export this run (zip: JSON + CSV)", _bundle(res), f"{res['run_id']}.zip", "application/zip")


def _bundle(res):
    import io, tempfile, os
    fd, name = tempfile.mkstemp(suffix=".zip"); os.close(fd)
    try:
        W.export_bundle(res, name)
        return open(name, "rb").read()
    finally:
        os.unlink(name)
