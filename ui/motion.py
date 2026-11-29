"""Motion Analysis: trajectory, x/y(t), v(t), a(t), tables, CSV export."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import vision
from .common import STRETCH, INK, TEAL, AMBER, get_lib, goto, badge, page_header, exp_label, show_video


def _source_picker(lib):
    exps = lib.list_experiments()
    cur = st.session_state.get("current")
    opts = {}
    if cur:
        opts["● Current Lab result (unsaved)"] = ("cur", None)
    for m in exps:
        opts[exp_label(m)] = ("lib", m["id"])
    if not opts:
        return None
    labels = list(opts)
    pre = st.session_state.get("analysis_id")
    idx = next((i for i, l in enumerate(labels) if opts[l][1] == pre), 0)
    sel = st.selectbox("Experiment", labels, index=idx)
    kind, eid = opts[sel]
    if kind == "cur":
        return dict(id="current", data=cur.get("motion_data", cur["result"].data), source=cur["source"], kind="?", meta={},
                    video=cur.get("video"), video_declared=cur.get("video"))
    m = lib.meta(eid)
    return dict(id=eid, data=lib.load_track(eid), source=m.get("source", "uploaded"), kind=m.get("kind", "?"), meta=m,
                video=lib.video_path(eid), video_declared=m.get("video"))


def render():
    page_header("Motion Analysis", "Extracted trajectory and numerically derived kinematics.")
    lib = get_lib()
    item = _source_picker(lib)
    if item is None:
        st.info("No motion data yet. Track a video in the **Experiment Lab** or load synthetic experiments in the "
                "**Experiment Library**.")
        st.button("Go to Experiment Lab →", on_click=goto, args=("Experiment Lab",))
        return
    st.markdown(badge(item["source"]), unsafe_allow_html=True)
    data = item["data"]
    vcol, mcol = st.columns([3, 2])
    if item.get("video"):
        show_video(vcol, item["video"], "Source video (re-encoded to H.264 for the browser if necessary).")
    elif item.get("video_declared"):
        vcol.error(f"Video file missing for {item['id']}: {item['video_declared']}")
    else:
        vcol.info("No video stored for this experiment (imported from CSV).")
    mcol.markdown("**Provenance**")
    mcol.json({k: v for k, v in (item.get("meta") or {}).items() if k in
               ("name", "kind", "source", "fps", "px_per_m", "origin_px", "detection_rate", "notes")}, expanded=True)
    if len(data) < 5:
        st.error("Fewer than 5 tracked points: not enough for velocity/acceleration."); return
    c1, c2 = st.columns(2)
    sm = c1.slider("Savitzky–Golay smoothing window (0 = off, raw differences)", 0, 21, 0, step=2)
    c2.caption("Differentiation amplifies tracking noise (acceleration most). Smoothing here is for display only: "
               "equation discovery always uses the raw positions.")
    try:
        k = vision.kinematics(data, smooth_window=sm)
    except ValueError as e:
        st.error(str(e)); return

    m = st.columns(5)
    m[0].metric("Samples", len(k)); m[1].metric("Duration", f"{k.t.iloc[-1] - k.t.iloc[0]:.2f} s")
    m[2].metric("Max height y", f"{k.y.max():.2f} m"); m[3].metric("Range Δx", f"{k.x.max() - k.x.min():.2f} m")
    m[4].metric("Max speed", f"{k.speed.max():.2f} m/s")

    fig = go.Figure(go.Scatter(x=k.x, y=k.y, mode="lines+markers", line=dict(color=TEAL),
                               marker=dict(color=INK, size=5), name="tracked",
                               customdata=k.t, hovertemplate="x=%{x:.3f} m<br>y=%{y:.3f} m<br>t=%{customdata:.3f} s"))
    fig.update_layout(title="Trajectory (observed)", xaxis_title="x (m)", yaxis_title="y (m)", height=420)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, **STRETCH)

    for title, (a, b), unit in (("Position", ("x", "y"), "m"), ("Velocity", ("vx", "vy"), "m/s"),
                                ("Acceleration", ("ax", "ay"), "m/s²")):
        f = make_subplots(rows=1, cols=2, subplot_titles=(f"{a}(t)", f"{b}(t)"), shared_xaxes=False)
        for j, col in enumerate((a, b), 1):
            f.add_trace(go.Scatter(x=k.t, y=k[col], mode="lines+markers", marker=dict(size=4),
                                   line=dict(color=INK if title == "Position" else TEAL if j == 1 else AMBER),
                                   name=col, showlegend=False), row=1, col=j)
            f.update_xaxes(title_text="t (s)", row=1, col=j); f.update_yaxes(title_text=f"{col} ({unit})", row=1, col=j)
        f.update_layout(title=f"{title}-time", height=330)
        st.plotly_chart(f, **STRETCH)
    st.caption(f"Descriptive median of numerical a_y: {k.ay.median():.2f} m/s² (derived from finite differences, "
               "noisy, not a discovery result).")

    st.markdown("#### Numerical data")
    st.dataframe(k.round(5), hide_index=True, **STRETCH, height=300)
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Kinematics CSV (t, x, y, v, a)", k.to_csv(index=False).encode(),
                       f'{item["id"]}_kinematics.csv', "text/csv")
    d2.download_button("⬇ Raw track CSV (t, x, y)",
                       pd.DataFrame(data, columns=["t", "x", "y"]).to_csv(index=False).encode(),
                       f'{item["id"]}_track.csv', "text/csv")
    if item["id"] == "current":
        st.info("This result is not saved yet. Save it in the Experiment Lab to use it for equation discovery.")
    st.button("Go to Equation Discovery →", on_click=goto, args=("Equation Discovery",))
