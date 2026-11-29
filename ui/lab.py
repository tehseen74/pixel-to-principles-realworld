"""Experiment Lab: upload -> preview -> configure tracking & calibration -> track -> save."""
import hashlib
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import vision
from src.workflow import WorkflowError
from .common import STRETCH, ROOT, WORKSPACE, INK, TEAL, AMBER, RED, get_lib, goto, badge, page_header, show_video

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm", "m4v"]


def _frame_fig(frame, roi=None, sample=None, origin=None, ref=None, trail=None, current=None):
    h, w = frame.shape[:2]
    fig = px.imshow(frame)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=min(520, int(560 * h / max(w, 1)) + 20),
                      coloraxis_showscale=False)
    fig.update_xaxes(showgrid=False, visible=True, title="x (px)")
    fig.update_yaxes(showgrid=False, visible=True, title="y (px)")
    if roi:
        x, y, rw, rh = roi
        fig.add_shape(type="rect", x0=x, y0=y, x1=x + rw, y1=y + rh, line=dict(color=AMBER, width=2, dash="dash"))
    if trail is not None and len(trail):
        fig.add_trace(go.Scatter(x=trail[:, 0], y=trail[:, 1], mode="lines", line=dict(color=TEAL, width=2), name="trail"))
    if current is not None:
        fig.add_trace(go.Scatter(x=[current[0]], y=[current[1]], mode="markers",
                                 marker=dict(color="#FFFFFF", size=12, line=dict(color=RED, width=3)), name="detected"))
    pts = [(p, n, c, s) for p, n, c, s in (
        (sample, "sample point", "#00E5FF", "cross"), (origin, "origin (0, 0)", "#FFFFFF", "x")) if p is not None]
    for p, n, c, s in pts:
        fig.add_trace(go.Scatter(x=[p[0]], y=[p[1]], mode="markers", marker=dict(color=c, size=11, symbol=s,
                                 line=dict(color=INK, width=1)), name=n))
    if ref is not None:
        fig.add_trace(go.Scatter(x=[ref[0][0], ref[1][0]], y=[ref[0][1], ref[1][1]], mode="lines+markers",
                                 line=dict(color="#FF4DA6", width=2), name="reference length"))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.02, bgcolor="rgba(14,22,33,.7)"))
    return fig


def _store_upload(up):
    key = (up.name, up.size)
    if st.session_state.get("lab_upload_key") != key:
        updir = WORKSPACE / "uploads"; updir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha1(up.getvalue()).hexdigest()[:10]
        p = updir / f"{h}_{Path(up.name).name}"
        p.write_bytes(up.getvalue())
        st.session_state.update(lab_upload_key=key, lab_video=str(p), lab_source="uploaded",
                                lab_name=Path(up.name).stem, current=None)
    return st.session_state["lab_video"]


def render():
    page_header("Experiment Lab", "Upload a video, set up tracking and calibration, and extract motion data.")
    lib = get_lib()

    # ---------------------------------------------------------------- 1. source
    st.markdown("#### 1 · Video")
    src_col, syn_col = st.columns([3, 2])
    up = src_col.file_uploader("Upload a video (a single, saturated-colour object moving in front of the camera)",
                               type=VIDEO_TYPES)
    syn = sorted((ROOT / "data" / "synthetic").glob("*.mp4"))
    choice = syn_col.selectbox("…or use a bundled synthetic video", ["—"] + [p.name for p in syn],
                               help="Rendered video with known calibration.")
    real_dir = ROOT / "data" / "real_world"
    real_videos = sorted(real_dir.glob("*/*.mp4")) if real_dir.exists() else []
    real_choice = st.selectbox("…or use a downloaded real-world sample",
                               ["—"] + [f"{p.parent.name} / {p.name}" for p in real_videos],
                               help="Download the Morpheus sample clips with scripts/download_real_world_dataset.py.")
    if up is not None:
        path = _store_upload(up)
    elif real_choice != "—":
        selected = real_videos[ [f"{p.parent.name} / {p.name}" for p in real_videos].index(real_choice) ]
        path = str(selected)
        if st.session_state.get("lab_video") != path:
            st.session_state.update(lab_video=path, lab_source="real-world", lab_name=selected.stem,
                                    lab_upload_key=None, current=None)
    elif choice != "—":
        path = str(ROOT / "data" / "synthetic" / choice)
        if st.session_state.get("lab_video") != path:
            st.session_state.update(lab_video=path, lab_source="synthetic", lab_name=Path(choice).stem,
                                    lab_upload_key=None, current=None)
    else:
        path = st.session_state.get("lab_video")
    if path and not Path(path).exists():
        st.error(f"Video file not found: {path}. Re-upload it or choose a bundled synthetic video.")
        return
    if not path:
        st.info("Upload a video or pick a synthetic one to begin.")
        return
    source = st.session_state.get("lab_source", "uploaded")
    st.markdown(badge(source), unsafe_allow_html=True)

    try:
        info = vision.video_info(path)
    except vision.TrackingError as e:
        st.error(f"Cannot read this video: {e}. Try re-encoding it as H.264 MP4."); return
    pv, meta = st.columns([3, 2])
    with pv:
        if not show_video(st, path):
            st.caption("Playback failed; the frame viewer below still works and tracking is unaffected.")
    with meta:
        st.metric("Resolution", f'{info["width"]} × {info["height"]} px')
        a, b = st.columns(2)
        a.metric("Frames", info["n_frames"]); b.metric("Duration", f'{info["duration"]:.2f} s')
        if not info["fps_reported"]:
            st.warning("The file does not report a valid frame rate; 30 fps assumed. Set the true FPS below.")
    if info["n_frames"] < 12:
        st.warning("Very short video: equation discovery needs at least ~12 tracked frames per experiment.")

    fidx = st.slider("Preview frame", 0, max(info["n_frames"] - 1, 0), 0, key=f"pv_{Path(path).name}") if info["n_frames"] > 1 else 0
    try:
        frame = vision.read_frame(path, fidx)
    except vision.TrackingError as e:
        st.error(str(e)); return
    H, W = frame.shape[:2]

    # ---------------------------------------------------------------- 2. tracking config
    st.markdown("#### 2 · Tracking")
    c1, c2 = st.columns([1, 1])
    with c1:
        mode = st.radio("Object colour", ["Preset colour", "Sample from frame", "Manual HSV"], horizontal=True)
        ranges, sample = vision.RED_RANGES, None
        if mode == "Preset colour":
            name = st.selectbox("Colour", list(vision.PRESET_COLOURS), index=0)
            ranges = vision.PRESET_COLOURS[name]
        elif mode == "Sample from frame":
            st.caption("Hover over the frame on the right to read pixel coordinates, then enter a point ON the object.")
            sx = st.number_input("Sample x (px)", 0, W - 1, W // 2); sy = st.number_input("Sample y (px)", 0, H - 1, H // 2)
            t1, t2 = st.columns(2)
            htol = t1.slider("Hue tolerance", 2, 30, 10); stol = t2.slider("Sat/Val tolerance", 20, 120, 70)
            sample = (sx, sy)
            try:
                ranges, hsv = vision.hsv_ranges_from_sample(frame, sample, 4, htol, stol, stol)
                st.caption(f"Sampled HSV ≈ ({hsv[0]:.0f}, {hsv[1]:.0f}, {hsv[2]:.0f})")
            except vision.TrackingError as e:
                st.error(str(e)); ranges = None
        else:
            h1, h2 = st.slider("Hue range (0–180)", 0, 180, (0, 10))
            smin = st.slider("Min saturation", 0, 255, 120); vmin = st.slider("Min value", 0, 255, 80)
            ranges = (((h1, smin, vmin), (h2, 255, 255)),)
        use_roi = st.checkbox("Restrict search to a region of interest (ROI)")
        roi = None
        if use_roi:
            r1, r2 = st.columns(2); r3, r4 = st.columns(2)
            rx = r1.number_input("ROI x", 0, W - 1, 0); ry = r2.number_input("ROI y", 0, H - 1, 0)
            rw = r3.number_input("ROI width", 1, W, W); rh = r4.number_input("ROI height", 1, H, H)
            roi = (int(rx), int(ry), int(min(rw, W - rx)), int(min(rh, H - ry)))
        e1, e2 = st.columns(2)
        min_area = e1.number_input("Min blob area (px²)", 1, 5000, 5)
        min_rate = e2.slider("Min detection rate", 0.1, 1.0, 0.5)
        fps = e1.number_input("Frame rate (fps)", 1.0, 1000.0, float(info["fps"]), help="Timestamps = frame index / fps")
        max_frames = e2.number_input("Max frames (0 = all)", 0, 100000, 0)
    with c2:
        syn = source == "synthetic"
        # ------------------------------------------------------------ calibration
        st.markdown("**Calibration**")
        cal = st.radio("Scale", ["Known reference length", "Direct px / m"], horizontal=True, index=1 if syn else 0)
        ref = None
        if cal == "Direct px / m":
            ppm = st.number_input("Pixels per metre", 0.01, 100000.0, 40.0 if syn else 100.0)
        else:
            q = st.columns(4)
            p1x = q[0].number_input("P1 x", 0, W - 1, 0); p1y = q[1].number_input("P1 y", 0, H - 1, H // 2)
            p2x = q[2].number_input("P2 x", 0, W - 1, W // 2); p2y = q[3].number_input("P2 y", 0, H - 1, H // 2)
            length = st.number_input("Real distance P1–P2 (m)", 0.001, 1000.0, 1.0)
            ref = ((p1x, p1y), (p2x, p2y))
            try:
                ppm = vision.px_per_m_from_reference(*ref, length)
                st.caption(f"Scale = {ppm:.2f} px/m")
            except vision.TrackingError as e:
                st.error(str(e)); ppm = None
        o1, o2 = st.columns(2)
        ox = o1.number_input("Origin x (px)", 0.0, float(W), 40.0 if syn else 0.0)
        oy = o2.number_input("Origin y (px)", 0.0, float(H), float(H - 40) if syn else float(H))
        st.caption("Coordinates: x to the right, y UP, in metres from the origin pixel. "
                   "Put the origin on a physically meaningful point (e.g. release point or ground).")
        fig = _frame_fig(frame, roi, sample, (ox, oy), ref)
        st.plotly_chart(fig, **STRETCH)
        if ranges is not None:
            m = vision.mask_preview(frame, ranges, roi)
            st.caption(f"Tracker mask on this frame: {int((m > 0).sum())} px matched")
            st.image(m, clamp=True, **STRETCH)

    # ---------------------------------------------------------------- 3. track
    st.markdown("#### 3 · Process")
    go_btn = st.button("▶ Track object and extract motion", type="primary", disabled=(ranges is None or ppm is None))
    if go_btn:
        try:
            with st.spinner("Tracking frames …"):
                res = vision.track_video(path, fps=float(fps), px_per_m=float(ppm), origin=(float(ox), float(oy)),
                                         hsv_ranges=ranges, roi=roi, min_area=int(min_area),
                                         min_detection_rate=float(min_rate), max_frames=int(max_frames) or None)
            st.session_state["current"] = dict(
                name=st.session_state.get("lab_name", "experiment"), source=source, video=path, result=res,
                settings=dict(fps=float(fps), px_per_m=float(ppm), origin_px=[float(ox), float(oy)], roi=roi,
                              min_area=int(min_area), hsv_ranges=[list(map(list, r)) for r in ranges],
                              calibration="reference" if ref else "direct"))
        except (vision.TrackingError, ValueError) as e:
            st.session_state["current"] = None
            st.error(f"Tracking failed: {e}")
            st.caption("Hints: check the colour mask above (the object should be white, background black); "
                       "widen the tolerance, relax the ROI, or lower the minimum detection rate.")

    cur = st.session_state.get("current")
    if not cur or cur.get("video") != path:
        return
    res = cur["result"]
    st.success(f"Tracked {res.n_detected} of {res.n_frames} frames ({100 * res.detection_rate:.0f}%) at {res.fps:.1f} fps.")
    gaps = int(np.sum(np.diff(res.frame_indices) > 1))
    if res.detection_rate < 0.9 or gaps:
        st.warning(f"{gaps} gap(s) in detection; the object was lost in {res.n_frames - res.n_detected} frame(s). "
                   "Timestamps stay correct, but check the mask and lighting.")
    k = st.slider("Inspect tracking at frame", 0, res.n_frames - 1, 0, key=f"insp_{Path(path).name}_{res.n_frames}")
    det = np.where(res.frame_indices <= k)[0]
    try:
        f2 = vision.read_frame(path, k)
        cur_pt = res.pixels[det[-1]] if len(det) and res.frame_indices[det[-1]] == k else None
        st.plotly_chart(_frame_fig(f2, roi, None, (ox, oy), None, res.pixels[det] if len(det) else None, cur_pt),
                        **STRETCH)
    except vision.TrackingError as e:
        st.warning(str(e))
    st.dataframe(__import__("pandas").DataFrame(res.data, columns=["t [s]", "x [m]", "y [m]"]).head(8),
                 hide_index=True, **STRETCH)

    # ---------------------------------------------------------------- 4. save
    st.markdown("#### 4 · Save")
    with st.form("save_exp"):
        s1, s2 = st.columns(2)
        name = s1.text_input("Experiment name", cur["name"])
        kind = s2.selectbox("Motion type (label only)", ["free_fall", "projectile", "other"],
                            index=0 if "free" in cur["name"] else 1 if "proj" in cur["name"] else 0)
        notes = st.text_area("Notes", "")
        ok = st.form_submit_button("Save to Experiment Library")
    if ok:
        try:
            eid = lib.save_experiment(name or "experiment", res.data, kind=kind, source=cur["source"],
                                      video_path=cur["video"],
                                      meta=dict(notes=notes, tracking=cur["settings"], fps=res.fps,
                                                detection_rate=res.detection_rate))
            st.session_state["analysis_id"] = eid
            st.success(f"Saved as **{eid}**.")
        except WorkflowError as e:
            st.error(str(e))
    st.button("Go to Motion Analysis →", on_click=goto, args=("Motion Analysis",))
