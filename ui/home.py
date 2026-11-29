import streamlit as st
from .common import STRETCH, get_lib, goto, badge


def render():
    st.markdown('<div class="pp-hero"><div class="pp-kicker">Physics from video</div><h1>From Pixels to Principles</h1>'
                '<p>Learning interpretable physical laws from video: computer vision → motion extraction → '
                'symbolic equation discovery → held-out validation.</p></div>', unsafe_allow_html=True)
    lib = get_lib(); exps = lib.list_experiments()
    c = st.columns(4)
    c[0].metric("Experiments in library", len(exps))
    c[1].metric("Synthetic", sum(e.get("source") == "synthetic" for e in exps))
    c[2].metric("User videos / data", sum(e.get("source") != "synthetic" for e in exps))
    c[3].metric("Saved discovery runs", len(lib.list_runs()))

    st.markdown("### Scientific objective")
    st.write("Instead of choosing a known equation and fitting its constants, the system searches a space of "
             "mathematical expressions for relationships that describe the tracked motion, then checks them on "
             "**whole experiments it never saw**. The current focus is projectile and free-fall motion, where "
             "the discovered vertical law can be compared with constant-acceleration kinematics and the "
             "horizontal law with uniform motion.")
    st.markdown("### Workflow")
    steps = [("1 · Experiment Lab", "Upload a video, choose the tracked colour / ROI, calibrate pixels → metres, track."),
             ("2 · Motion Analysis", "Inspect trajectory, position / velocity / acceleration; export CSV."),
             ("3 · Equation Discovery", "Genetic-programming symbolic regression across experiments; ranked candidates."),
             ("4 · Scientific Validation", "Observed vs predicted on held-out experiments; errors, noise sensitivity, limits."),
             ("5 · Experiment Library", "Compare trajectories, revisit runs, export everything.")]
    for t, d in steps:
        st.markdown(f'<div class="pp-step"><b>{t}</b> — {d}</div>', unsafe_allow_html=True)

    st.markdown("### Two modelling modes (always labelled)")
    a, b = st.columns(2)
    a.markdown(f'<div class="pp-card">{badge("unconstrained")}<br><br>Plain symbolic regression over '
               'the variables (t, x₀, y₀, vx, vy). No physics is imposed. This is the genuine discovery method.</div>',
               unsafe_allow_html=True)
    b.markdown(f'<div class="pp-card">{badge("anchored")}<br><br><b>Optional.</b> Fixes two <i>definitional</i> terms '
               '(initial position + initial velocity·t) and evolves the rest. Often more accurate, but part of the '
               'structure is imposed, so it must not be reported as independent discovery.</div>', unsafe_allow_html=True)

    st.markdown("### Available experiments")
    if exps:
        import pandas as pd
        df = pd.DataFrame([dict(id=e["id"], kind=e.get("kind"), source=e.get("source"), points=e["n_points"],
                                duration_s=round(e["duration_s"], 2)) for e in exps])
        st.dataframe(df, hide_index=True, **STRETCH)
    else:
        st.info("The library is empty. Load the bundled synthetic experiments or upload your own video.")
    c1, c2 = st.columns(2)
    c1.button("Open Experiment Lab →", on_click=goto, args=("Experiment Lab",))
    c2.button("Open Experiment Library →", on_click=goto, args=("Experiment Library",))
