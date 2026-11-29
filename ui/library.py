"""Experiment Library: browse, compare, import, export, revisit runs."""
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import vision
from src.workflow import WorkflowError
from .common import STRETCH, ROOT, SEQ, get_lib, badge, page_header, exp_label, show_video


def _track(video, fps, ppm, origin):
    return vision.track(video, fps=fps, px_per_m=ppm, origin=origin)


def render():
    page_header("Experiment Library", "All saved experiments and discovery runs.")
    lib = get_lib()
    exps = lib.list_experiments()

    a, b = st.columns(2)
    with a:
        if st.button("Load bundled SYNTHETIC experiments"):
            try:
                with st.spinner("Tracking bundled synthetic videos …"):
                    added = lib.import_synthetic(ROOT / "data", _track)
                st.success(f"Added {len(added)} synthetic experiments." if added else "Already loaded.")
                st.rerun()
            except (OSError, ValueError, KeyError) as e:
                st.error(f"Could not load synthetic set: {e}")
    with b:
        csvs = st.file_uploader("Import tracked data (CSV with columns t, x, y in seconds / metres)", type=["csv"],
                                accept_multiple_files=True)
        kind = st.selectbox("Motion type for imported CSVs", ["free_fall", "projectile", "other"])
        if csvs and st.button("Import CSV files"):
            for f in csvs:
                try:
                    df = pd.read_csv(f)
                    df.columns = [c.strip().lower() for c in df.columns]
                    lib.save_experiment(f.name.rsplit(".", 1)[0], df[["t", "x", "y"]].to_numpy(float), kind=kind,
                                        source="uploaded", meta=dict(notes="Imported from CSV (no video)."))
                    st.success(f"Imported {f.name}")
                except (KeyError, ValueError, WorkflowError) as e:
                    st.error(f"{f.name}: {e}")
            st.rerun()

    exps = lib.list_experiments()
    if not exps:
        st.info("The library is empty."); return
    table = pd.DataFrame([dict(id=e["id"], name=e.get("name"), kind=e.get("kind"), source=e.get("source"),
                               points=e["n_points"], duration_s=round(e["duration_s"], 2),
                               fps=e.get("fps"), created=e.get("created")) for e in exps])
    st.dataframe(table, hide_index=True, **STRETCH)
    st.download_button("⬇ Library index (CSV)", table.to_csv(index=False).encode(), "experiment_library.csv", "text/csv")

    st.markdown("#### Compare trajectories")
    labels = {exp_label(e): e["id"] for e in exps}
    sel = st.multiselect("Experiments", list(labels), default=list(labels)[:4])
    if sel:
        f1, f2 = go.Figure(), go.Figure()
        for i, l in enumerate(sel):
            eid = labels[l]; d = lib.load_track(eid); col = SEQ[i % len(SEQ)]
            f1.add_trace(go.Scatter(x=d[:, 1], y=d[:, 2], mode="lines+markers", name=eid, line=dict(color=col),
                                    marker=dict(size=4)))
            f2.add_trace(go.Scatter(x=d[:, 0], y=d[:, 2], mode="lines+markers", name=eid, line=dict(color=col),
                                    marker=dict(size=4)))
        f1.update_layout(title="Trajectories y(x)", xaxis_title="x (m)", yaxis_title="y (m)", height=380)
        f2.update_layout(title="Height y(t)", xaxis_title="t (s)", yaxis_title="y (m)", height=380)
        c1, c2 = st.columns(2); c1.plotly_chart(f1, **STRETCH); c2.plotly_chart(f2, **STRETCH)
        if any(lib.meta(labels[l]).get("source") == "synthetic" for l in sel):
            st.caption("Selection includes synthetic experiments (rendered, not real footage).")

    st.markdown("#### Experiment details")
    one = st.selectbox("Inspect", list(labels), key="lib_inspect")
    eid = labels[one]; m = lib.meta(eid)
    st.markdown(badge(m.get("source", "uploaded")), unsafe_allow_html=True)
    v1, v2 = st.columns([2, 3])
    declared = m.get("video")
    if declared:
        vp = lib.video_path(eid)
        if vp is None:
            v1.error(f"Video file missing: {lib.exp_dir / eid / declared}")
        else:
            show_video(v1, vp)
    else:
        v1.info("No video stored for this experiment (imported from CSV).")
    v2.json(m, expanded=False)
    d = lib.load_track(eid)
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Track CSV", pd.DataFrame(d, columns=["t", "x", "y"]).to_csv(index=False).encode(), f"{eid}_track.csv", "text/csv")
    if c3.button("🗑 Delete this experiment"):
        lib.delete_experiment(eid); st.rerun()

    st.markdown("#### Previous discovery runs")
    runs = lib.list_runs()
    if not runs:
        st.caption("No saved runs yet.")
    else:
        st.dataframe(pd.DataFrame(runs), hide_index=True, **STRETCH)
        pick = st.selectbox("Open run in Scientific Validation", [r["run_id"] for r in runs])
        if st.button("Load run"):
            st.session_state["run"] = lib.load_run(pick); st.session_state.pop("run_tracks", None)
            st.session_state["nav"] = "Scientific Validation"; st.rerun()
