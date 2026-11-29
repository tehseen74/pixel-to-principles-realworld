"""Experiment Lab: upload -> preview -> configure tracking & calibration -> track -> save."""
import hashlib
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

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
        mode = st.radio("Object colour", ["Preset colour", "Sample from frame", "Manual HSV"], horizontal=True,
                        index=0 if source == "synthetic" else 1)
        ranges, sample = vision.RED_RANGES, None
        if mode == "Preset colour":
            name = st.selectbox("Colour", list(vision.PRESET_COLOURS), index=0)
            ranges = vision.PRESET_COLOURS[name]
        elif mode == "Sample from frame":
            st.caption("Click the coloured part of the object in the frame, or enter its full-frame pixel coordinates.")
            tol1, tol2, tol3 = st.columns(3)
            htol = tol1.slider("Hue tolerance", 1, 60, 5)
            stol = tol2.slider("Saturation tolerance", 10, 200, 20)
            vtol = tol3.slider("Brightness tolerance", 10, 200, 20)
            radius = st.slider("Sampling patch radius (px)", 0, 8, 2)
            frame_key = f"{path}:{fidx}"
            if st.session_state.get("lab_sample_frame_key") != frame_key:
                st.session_state.update(lab_sample_frame_key=frame_key, lab_sample_click_time=None,
                                        lab_sample_x=W // 2, lab_sample_y=H // 2)
            click = streamlit_image_coordinates(
                frame, width=min(W, 640), key=f"sample_{hashlib.sha1(frame_key.encode()).hexdigest()[:12]}",
                cursor="crosshair",
            )
            if click and click.get("unix_time") != st.session_state.get("lab_sample_click_time"):
                try:
                    point = vision.image_point_to_frame((click["x"], click["y"]),
                                                        (click["width"], click["height"]), frame.shape)
                    st.session_state.update(lab_sample_x=point[0], lab_sample_y=point[1],
                                            lab_sample_click_time=click.get("unix_time"))
                    st.success(f"Selected pixel: ({point[0]}, {point[1]})")
                except (KeyError, TypeError, ValueError, vision.TrackingError) as e:
                    st.error(f"Could not use that image point: {e}")
            sx_col, sy_col = st.columns(2)
            sx = sx_col.number_input("Sample x (px)", 0, W - 1, key="lab_sample_x")
            sy = sy_col.number_input("Sample y (px)", 0, H - 1, key="lab_sample_y")
            sample = (sx, sy)
            try:
                ranges, hsv = vision.hsv_ranges_from_sample(frame, sample, radius, htol, stol, vtol)
                st.caption(f"Sampled HSV ≈ ({hsv[0]:.0f}, {hsv[1]:.0f}, {hsv[2]:.0f})")
            except vision.TrackingError as e:
                st.warning(str(e)); ranges = None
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
        min_area = e1.number_input("Min object area (px²)", 1, 5000, 5 if source == "synthetic" else 10)
        min_rate = e2.slider("Expected minimum detection rate", 0.1, 1.0, 0.75,
                             help="Used to warn about weak tracks; tracking still shows detections for adjustment.")
        fps = e1.number_input("Frame rate (fps)", 1.0, 1000.0, float(info["fps"]), help="Timestamps = frame index / fps")
        max_frames = e2.number_input("Max frames (0 = all)", 0, 100000, 0)
        morphology = st.select_slider("Noise cleanup strength", options=[1, 3, 5],
                                      value=1 if source == "synthetic" else 3,
                                      format_func=lambda value: "Off" if value == 1 else f"{value} px")
        diagonal = float(np.hypot(W, H))
        max_link = max(10, int(diagonal * 0.4))
        link_distance = st.slider(
            "Maximum movement per frame (px)", 5, max_link,
            min(max(12, int(diagonal * 0.06)), max_link),
            help="Limits jumps to other same-colour objects; increase for fast objects.",
        )
        max_gap = st.slider("Recover after missed frames", 0, 15, 3,
                            help="After this many consecutive misses the tracker stops reacquiring distant blobs.")
    with c2:
        st.markdown("**Frame preview**")
        st.caption("ROI is shown in full-frame pixels. Coordinates remain referenced to the full frame.")
        fig = _frame_fig(frame, roi, sample)
        st.plotly_chart(fig, **STRETCH)
        if ranges is not None:
            m = vision.mask_preview(frame, ranges, roi, int(morphology))
            st.caption(f"Tracker mask on this frame: {int((m > 0).sum())} px matched")
            st.image(m, clamp=True, **STRETCH)

    # ---------------------------------------------------------------- 3. track and inspect
    st.markdown("#### 3 · Track and inspect")
    track_settings = dict(source=source, fps=float(fps), roi=roi, min_area=int(min_area),
                          hsv_ranges=ranges, morphology_kernel=int(morphology),
                          max_link_distance=float(link_distance), max_gap_frames=int(max_gap),
                          max_frames=int(max_frames) or None)
    go_btn = st.button("▶ Track object and extract motion", type="primary", disabled=(ranges is None))
    if go_btn:
        try:
            with st.spinner("Tracking frames …"):
                res = vision.track_video(
                    path, fps=float(fps), px_per_m=1.0, origin=(0.0, 0.0), hsv_ranges=ranges, roi=roi,
                    min_area=int(min_area), min_frames=1, min_detection_rate=0.0,
                    max_frames=int(max_frames) or None, morphology_kernel=int(morphology),
                    max_link_distance=float(link_distance), max_gap_frames=int(max_gap),
                )
            st.session_state["current"] = dict(
                name=st.session_state.get("lab_name", "experiment"), source=source, video=path, result=res,
                settings=track_settings,
            )
        except (vision.TrackingError, ValueError) as e:
            st.session_state["current"] = None
            st.error(f"Tracking failed: {e}")
            st.caption("Hints: check the colour mask above (the object should be white, background black); "
                       "widen the tolerance, relax the ROI, or adjust the minimum object area.")

    cur = st.session_state.get("current")
    if not cur or cur.get("video") != path or cur.get("settings") != track_settings:
        return
    res = cur["result"]
    st.success(f"Tracked {res.n_detected} of {res.n_frames} frames ({100 * res.detection_rate:.0f}%) "
               f"at {res.fps:.1f} fps.")
    gaps = int(np.sum(np.diff(res.frame_indices) > 1))
    max_gap = int(np.max(np.diff(res.frame_indices) - 1)) if len(res.frame_indices) > 1 else 0
    unreliable = res.detection_rate < min_rate or gaps > 0
    if unreliable:
        st.warning(f"{gaps} gap(s) in detection; the object was lost in {res.n_frames - res.n_detected} frame(s). "
                   "Missing positions are not interpolated. Review the overlay and mask before saving.")
    k = st.slider("Inspect tracking at frame", 0, res.n_frames - 1, 0,
                  key=f"insp_{Path(path).name}_{res.n_frames}")
    det = np.where(res.frame_indices <= k)[0]
    try:
        f2 = vision.read_frame(path, k)
        cur_pt = res.pixels[det[-1]] if len(det) and res.frame_indices[det[-1]] == k else None
        preview_col, mask_col = st.columns(2)
        preview_col.markdown("**Original frame and detected trajectory**")
        preview_col.plotly_chart(_frame_fig(f2, roi, None, trail=res.pixels[det] if len(det) else None,
                                            current=cur_pt), **STRETCH)
        mask_col.markdown("**Binary colour mask**")
        mask_col.image(vision.mask_preview(f2, ranges, roi, int(morphology)), clamp=True, **STRETCH)
    except vision.TrackingError as e:
        st.warning(str(e))

    # ---------------------------------------------------------------- 4. calibrate
    st.markdown("#### 4 · Calibrate")
    syn = source == "synthetic"
    cal_key = hashlib.sha1(str(path).encode()).hexdigest()[:12]
    cal = st.radio("Scale", ["Known reference length", "Direct px / m"], horizontal=True,
                   index=1 if syn else 0, key=f"cal_mode_{cal_key}")
    ref = None
    if cal == "Direct px / m":
        ppm = st.number_input("Pixels per metre", 0.01, 100000.0, 40.0 if syn else 100.0,
                              key=f"ppm_{cal_key}")
    else:
        q = st.columns(4)
        p1x = q[0].number_input("P1 x", 0, W - 1, 0, key=f"p1x_{cal_key}")
        p1y = q[1].number_input("P1 y", 0, H - 1, H // 2, key=f"p1y_{cal_key}")
        p2x = q[2].number_input("P2 x", 0, W - 1, W // 2, key=f"p2x_{cal_key}")
        p2y = q[3].number_input("P2 y", 0, H - 1, H // 2, key=f"p2y_{cal_key}")
        length = st.number_input("Real distance P1–P2 (m)", 0.001, 1000.0, 1.0, key=f"length_{cal_key}")
        ref = ((p1x, p1y), (p2x, p2y))
        try:
            ppm = vision.px_per_m_from_reference(*ref, length)
            st.caption(f"Scale = {ppm:.2f} px/m")
        except vision.TrackingError as e:
            st.error(str(e)); ppm = None
    o1, o2 = st.columns(2)
    ox = o1.number_input("Origin x (px)", 0.0, float(W), 40.0 if syn else 0.0, key=f"ox_{cal_key}")
    oy = o2.number_input("Origin y (px)", 0.0, float(H), float(H - 40) if syn else float(H),
                         key=f"oy_{cal_key}")
    st.caption("Coordinates: x to the right, y UP, in metres from this full-frame origin. "
               "Real-world clips need their own reference length or px/m calibration.")
    if ppm is None:
        return
    data = vision.pixels_to_motion(res.pixels, res.frame_indices, res.fps, float(ppm), (float(ox), float(oy)))
    cur["motion_data"] = data
    st.dataframe(__import__("pandas").DataFrame(data, columns=["t [s]", "x [m]", "y [m]"]).head(8),
                 hide_index=True, **STRETCH)

    # ---------------------------------------------------------------- 5. save
    st.markdown("#### 5 · Save")
    with st.form("save_exp"):
        if unreliable:
            confirm = st.checkbox("I reviewed the tracking preview and understand this track has misses or gaps.")
        else:
            confirm = True
        s1, s2 = st.columns(2)
        name = s1.text_input("Experiment name", cur["name"])
        kind = s2.selectbox("Motion type (label only)", ["free_fall", "projectile", "other"],
                            index=0 if "free" in cur["name"] else 1 if "proj" in cur["name"] else 0)
        notes = st.text_area("Notes", "")
        ok = st.form_submit_button("Save to Experiment Library", disabled=(res.n_detected < 3))
    if ok:
        if not confirm:
            st.warning("Confirm that you reviewed the unreliable tracking preview before saving.")
        else:
            try:
                tracking = dict(cur["settings"])
                tracking.update(px_per_m=float(ppm), origin_px=[float(ox), float(oy)],
                                calibration="reference" if ref else "direct")
                eid = lib.save_experiment(name or "experiment", data, kind=kind, source=source,
                                          video_path=path,
                                          meta=dict(notes=notes, tracking=tracking, fps=res.fps,
                                                    detection_rate=res.detection_rate, max_gap_frames=max_gap))
                st.session_state["analysis_id"] = eid
                st.success(f"Saved as **{eid}**.")
            except WorkflowError as e:
                st.error(str(e))
    if res.n_detected < 3:
        st.warning("At least 3 detected positions are required to save an experiment.")
    st.button("Go to Motion Analysis →", on_click=goto, args=("Motion Analysis",))
