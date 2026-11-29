"""From Pixels to Principles - scientific discovery from video.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="From Pixels to Principles", page_icon="◉", layout="wide")

from ui import common, home, lab, motion, discovery_page, validation, library, methodology  # noqa: E402

PAGES = {
    "Home": home.render,
    "Experiment Lab": lab.render,
    "Motion Analysis": motion.render,
    "Equation Discovery": discovery_page.render,
    "Scientific Validation": validation.render,
    "Experiment Library": library.render,
    "Methodology": methodology.render,
}

common.inject_css()
st.session_state.setdefault("nav", "Home")
with st.sidebar:
    st.markdown("### From Pixels to Principles")
    st.caption("Learning physical laws from video")
    st.radio("Navigate", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()
    lib = common.get_lib()
    st.caption(f"Library: {len(lib.list_experiments())} experiments · {len(lib.list_runs())} runs")
    if st.session_state.get("current"):
        st.caption("Unsaved Lab result in memory (save it in the Experiment Lab)")
    st.caption("Workspace: " + str(common.WORKSPACE))

try:
    PAGES[st.session_state["nav"]]()
except Exception as exc:                                    # noqa: BLE001 - last-resort guard, keep the app alive
    st.error(f"Unexpected error: {type(exc).__name__}: {exc}")
    st.exception(exc)
