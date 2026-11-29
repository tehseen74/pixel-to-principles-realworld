"""Equation Discovery: configure + run symbolic regression, show candidates and compare approaches."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import workflow as W
from .common import (STRETCH, KIND_COLOUR, get_lib, goto, badge, page_header, exp_label, load_tracks, gp_status,
                     pretty_latex)


def model_card(m, title=None):
    st.markdown(badge(m["kind"]), unsafe_allow_html=True)
    st.markdown(f"**{title or m['target'] + '(t)'}**")
    st.latex(f"{m['target']}(t) = " + pretty_latex(m["latex"]))
    if m["imposed_structure"]:
        st.markdown('<div class="pp-note">Part of this structure (initial position + initial velocity·t) is '
                    '<b>imposed by definition</b>; only the remaining terms were evolved. Not independent discovery.</div>',
                    unsafe_allow_html=True)
    c = st.columns(3)
    c[0].metric("Terms", m["n_terms"])
    te = m["summary"].get("held-out test", {})
    c[1].metric("Held-out RMSE", f'{te.get("RMSE", float("nan")):.4f} m')
    tr = m["summary"].get("train", {})
    c[2].metric("Train RMSE", f'{tr.get("RMSE", float("nan")):.4f} m')
    if m["coefficients"]:
        st.dataframe(pd.DataFrame(dict(term=list(m["coefficients"]), coefficient=list(m["coefficients"].values()))),
                     hide_index=True, **STRETCH)
    ip = m["interpretation"]
    if "implied_acceleration" in ip:
        st.metric("Implied constant acceleration (2·c_t²)", f'{ip["implied_acceleration"]:.3f} m/s²')
    st.caption(ip["note"])


def show_run(res):
    st.markdown(f"**Run `{res['run_id']}`** · trained on {len(res['train_ids'])} experiments · held-out: "
                f"{', '.join(res['test_ids'])} · {res['runtime_s']} s")
    models = res["models"]
    for tgt in res["config"]["targets"]:
        st.markdown(f"##### Target: {tgt}(t)")
        ms = [m for m in models if m["target"] == tgt]
        cols = st.columns(len(ms))
        for col, m in zip(cols, ms):
            with col:
                model_card(m)

    st.markdown("##### Approach comparison")
    rows = []
    for m in models:
        te, tr = m["summary"].get("held-out test", {}), m["summary"].get("train", {})
        rows.append({"target": m["target"], "approach": m["kind"] + (" (imposed structure)" if m["imposed_structure"] else ""),
                     "terms": m["n_terms"], "train RMSE": tr.get("RMSE"), "test MAE": te.get("MAE"),
                     "test RMSE": te.get("RMSE"), "test R²": te.get("R2"), "expression": m["expression"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    if not res["config"]["anchored"]:
        st.caption("Anchored refinement was not run. Enable it in the configuration to compare.")

    st.markdown("##### Candidate equations (accuracy vs. complexity)")
    for key, cands in res["candidates"].items():
        tgt, kind = key.split("/")
        df = pd.DataFrame(cands).drop(columns=["monos"], errors="ignore")
        df["rank"] = df.score.rank(method="first").astype(int)
        df = df.sort_values("rank")
        with st.expander(f"{tgt}(t) · {kind} · {len(df)} candidates", expanded=False):
            f = go.Figure(go.Scatter(x=df.n_terms, y=df.val_rmse, mode="markers",
                                     marker=dict(size=11, color=KIND_COLOUR[kind], opacity=.75),
                                     text=[f"rank {r}, seed {s}, parsimony {p}" for r, s, p in zip(df["rank"], df.seed, df.parsimony)],
                                     hovertemplate="%{text}<br>terms=%{x}<br>val RMSE=%{y:.4f}"))
            f.update_layout(title="Candidates: validation RMSE vs number of terms", xaxis_title="terms",
                            yaxis_title="validation RMSE (m)", height=320)
            st.plotly_chart(f, **STRETCH)
            st.dataframe(df[["rank", "seed", "parsimony", "n_terms", "val_rmse", "score"]], hide_index=True,
                         **STRETCH)
    st.button("Go to Scientific Validation →", on_click=goto, args=("Scientific Validation",))


def render():
    page_header("Equation Discovery", "Genetic-programming symbolic regression across experiments.")
    lib = get_lib()
    exps = lib.list_experiments()
    if len(exps) < W.MIN_EXPERIMENTS:
        st.info(f"Equation discovery needs at least {W.MIN_EXPERIMENTS} saved experiments "
                f"(you have {len(exps)}). Track more videos or import tracks in the Experiment Library.")
        st.button("Open Experiment Library →", on_click=goto, args=("Experiment Library",))
        return
    source_mode = st.radio(
        "Data sources",
        ["Both (all sources)", "Synthetic only", "Real-world / uploaded only"],
        horizontal=True,
        key="discovery_source_mode",
        help="Filtering never substitutes another source. Choose Both explicitly to pool datasets.",
    )
    if source_mode == "Synthetic only":
        eligible = [m for m in exps if m.get("source") == "synthetic"]
    elif source_mode == "Real-world / uploaded only":
        eligible = [m for m in exps if m.get("source") != "synthetic"]
    else:
        eligible = exps
    if len(eligible) < W.MIN_EXPERIMENTS:
        st.info(f"{source_mode} has {len(eligible)} saved experiments; at least {W.MIN_EXPERIMENTS} "
                "are required. Add more experiments from this source, or choose Both explicitly. "
                "No other source will be substituted.")
        st.button("Open Experiment Library →", on_click=goto, args=("Experiment Library",))
        return
    gp_ok, gp_msg = gp_status()
    if not gp_ok:
        st.error(gp_msg)
        return

    labels = {exp_label(m): m["id"] for m in eligible}
    sel = st.multiselect("Experiments to use", list(labels), default=list(labels))
    ids = [labels[l] for l in sel]
    srcs = {lib.meta(i).get("source") for i in ids}
    if len(srcs) > 1:
        st.warning("Selection mixes synthetic and real-world/uploaded data. Discovery will pool only the "
                   "experiments selected above; results are not directly comparable to either source alone.")
    if len(ids) < W.MIN_EXPERIMENTS:
        st.warning(f"Select at least {W.MIN_EXPERIMENTS} experiments for discovery; {len(ids)} selected.")
    c1, c2 = st.columns(2)
    held_mode = c1.radio("Held-out (test) experiments", ["Automatic", "Choose manually"], horizontal=True)
    test_ids = ()
    if held_mode == "Choose manually":
        test_ids = tuple(c1.multiselect("Held out (never used for fitting)", ids))
    else:
        frac = c1.slider("Held-out fraction", 0.1, 0.5, 0.25, 0.05)
    preset = c2.selectbox("Search effort", list(W.DiscoveryConfig.PRESETS), index=0,
                          help="Quick finishes in about a minute on a laptop; Thorough can take many minutes.")
    with st.expander("Advanced discovery parameters"):
        p = dict(W.DiscoveryConfig.PRESETS[preset])
        a1, a2, a3 = st.columns(3)
        gens = a1.number_input("Generations", 2, 200, p["generations"]); pop = a2.number_input("Population", 50, 5000, p["pop"])
        seeds_n = a3.number_input("Number of random seeds", 1, 8, len(p["seeds"]))
        pars = st.multiselect("Parsimony coefficients (higher → shorter expressions)", [0.0005, 0.002, 0.005, 0.01, 0.03],
                              default=list(p["parsimonies"]))
        b1, b2, b3 = st.columns(3)
        est = b1.selectbox("Initial-condition estimator", ["poly_head", "linear_head"],
                           help="poly_head fits a quadratic over the first frames (assumes smoothness only).")
        head = b2.number_input("Head frames", 4, 30, 10)
        pen = b3.number_input("Size penalty per term", 0.0, 0.2, 0.01, 0.005)
        fs = st.multiselect("Function set", ["add", "sub", "mul"], default=["add", "sub", "mul"],
                            help="Polynomial operators only (division/trig are not supported by the pruning stage).")
        targets = st.multiselect("Targets", ["y", "x"], default=["y", "x"])
    anchored = st.checkbox("Also run the optional PHYSICS-INFORMED anchored refinement (imposed structure)",
                           help="Fixes initial-position and initial-velocity terms by definition. Reported separately.")
    if anchored:
        st.markdown('<div class="pp-note">Anchored results are clearly labelled and must not be presented as unconstrained '
                    'discovery. The unconstrained model is always run as well.</div>', unsafe_allow_html=True)
    if not (fs and pars and targets):
        st.warning("Select at least one function, one parsimony value and one target."); return

    if st.button("▶ Run equation discovery", type="primary", disabled=(len(ids) < W.MIN_EXPERIMENTS)):
        cfg = W.DiscoveryConfig(seeds=tuple(range(int(seeds_n))), generations=int(gens), pop=int(pop),
                                parsimonies=tuple(pars), function_set=tuple(fs), size_penalty=float(pen),
                                estimator=est, head_frames=int(head), anchored=anchored, targets=tuple(targets),
                                test_ids=test_ids, test_fraction=(0.25 if held_mode != "Automatic" else frac))
        bar = st.progress(0.0, text="Starting …")
        try:
            tracks = load_tracks(lib, ids)
            res = W.run_discovery(tracks, cfg, progress=lambda f, msg: bar.progress(min(f, 1.0), text=msg))
            lib.save_run(W.strip_models(res))
            st.session_state["run"] = res
            st.session_state["run_tracks"] = tracks
            bar.empty()
            st.success(f"Finished in {res['runtime_s']} s and saved as {res['run_id']}.")
        except W.WorkflowError as e:
            bar.empty(); st.error(str(e))
        except Exception as e:                                         # noqa: BLE001 - never crash the app
            bar.empty(); st.error(f"Discovery failed unexpectedly: {type(e).__name__}: {e}")

    res = st.session_state.get("run")
    if res:
        st.divider()
        show_run(res)
