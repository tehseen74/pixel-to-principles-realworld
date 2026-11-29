"""Shared UI helpers: theme, plotly template, state, small widgets."""
import os
import re
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src import video as V
from src.workflow import Library

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("PIXELS_WORKSPACE", ROOT / "workspace"))

# Palette (dark scientific theme). Observations are ALWAYS light markers; model predictions are ALWAYS coloured lines.
BG, PANEL, BORDER, MUTED = "#0E1621", "#152231", "#25364A", "#8FA1B5"
INK, TEAL, AMBER, PURPLE, GREY, RED = "#E6EDF3", "#2DD4BF", "#F5A524", "#A78BFA", "#7A8CA0", "#F87171"
SEQ = [TEAL, AMBER, PURPLE, "#60A5FA", "#F472B6", "#A3E635", "#22D3EE", "#FB923C"]
KIND_COLOUR = {"unconstrained": TEAL, "anchored": PURPLE}

# ``use_container_width`` was deprecated in Streamlit 1.50 in favour of ``width="stretch"``.
try:
    from streamlit import __version__ as _st_version
    _v = tuple(int(x) for x in re.findall(r"\d+", _st_version)[:2])
except Exception:                                                    # noqa: BLE001
    _v = (0, 0)
STRETCH = dict(width="stretch") if _v >= (1, 50) else dict(use_container_width=True)

_AX = dict(gridcolor="#1E2D3F", zerolinecolor=BORDER, linecolor=BORDER, ticks="outside", tickcolor=BORDER)
pio.templates["pixels"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=INK),
    colorway=SEQ, paper_bgcolor=PANEL, plot_bgcolor=PANEL, xaxis=_AX, yaxis=_AX,
    margin=dict(l=60, r=20, t=50, b=50), legend=dict(orientation="h", y=1.12, x=0),
    title=dict(font=dict(size=15))))
pio.templates.default = "pixels"

CSS = f"""
<style>
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 1.6rem; max-width: 1280px;}}
h1, h2, h3, h4 {{letter-spacing: -0.01em;}}
h4 {{margin-top: 1.4rem; padding-bottom: 4px; border-bottom: 1px solid {BORDER};}}
section[data-testid="stSidebar"] {{border-right: 1px solid {BORDER};}}
div[data-testid="stMetric"] {{background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; padding: 10px 14px;}}
div[data-testid="stMetricLabel"] p {{font-size: 0.74rem; text-transform: uppercase; letter-spacing: .05em; color: {MUTED};}}
.pp-hero {{border: 1px solid {BORDER}; border-left: 4px solid {TEAL}; background: {PANEL}; border-radius: 8px;
          padding: 26px 32px; margin-bottom: 18px;}}
.pp-hero h1 {{margin: 0 0 6px 0; font-size: 2.0rem;}}
.pp-hero p {{color: {MUTED}; margin: 0; font-size: 1.02rem;}}
.pp-kicker {{color: {TEAL}; font-size: .74rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 600;}}
.pp-badge {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .72rem; font-weight: 600;
           letter-spacing: .04em; margin-right: 6px; border: 1px solid transparent;}}
.pp-syn {{color: {AMBER}; border-color: {AMBER}55; background: {AMBER}1A;}}
.pp-up {{color: #34D399; border-color: #34D39955; background: #34D3991A;}}
.pp-unc {{color: {TEAL}; border-color: {TEAL}55; background: {TEAL}1A;}}
.pp-anc {{color: {PURPLE}; border-color: {PURPLE}55; background: {PURPLE}1A;}}
.pp-card {{border: 1px solid {BORDER}; border-radius: 8px; padding: 14px 18px; background: {PANEL}; height: 100%;}}
.pp-step {{border-left: 3px solid {TEAL}; padding: 8px 14px; margin: 8px 0; background: {PANEL}; border-radius: 0 8px 8px 0;}}
.pp-note {{border: 1px solid {AMBER}66; background: {AMBER}12; border-radius: 8px; padding: 10px 14px; font-size: .92rem;}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def badge(kind):
    cls = {"synthetic": "pp-syn", "uploaded": "pp-up", "unconstrained": "pp-unc", "anchored": "pp-anc"}.get(kind, "pp-up")
    label = {"synthetic": "SYNTHETIC DATA", "uploaded": "USER DATA", "unconstrained": "UNCONSTRAINED DISCOVERY",
             "anchored": "ANCHORED · IMPOSED STRUCTURE"}.get(kind, kind.upper())
    return f'<span class="pp-badge {cls}">{label}</span>'


def pretty_latex(s):
    """sympy latex -> nicer symbols (vx -> v_x, x0 -> x_0 ...)."""
    s = re.sub(r"\bvx\b", r"v_{x}", s)
    s = re.sub(r"\bvy\b", r"v_{y}", s)
    return s


def get_lib():
    if "lib" not in st.session_state:
        st.session_state["lib"] = Library(WORKSPACE)
    return st.session_state["lib"]


def goto(page):
    st.session_state["nav"] = page


def page_header(title, sub=None):
    st.markdown(f"## {title}")
    if sub:
        st.caption(sub)


def exp_label(m):
    return f'{m["id"]} · {m.get("kind", "?")} · {"synthetic" if m.get("source") == "synthetic" else "user"}'


def load_tracks(lib, ids):
    return {i: lib.load_track(i) for i in ids}


@st.cache_resource(show_spinner=False)
def gp_status():
    """(ok, message). Imports gplearn AND fits a tiny model, because gplearn 0.4.x can import fine yet crash
    at fit() under scikit-learn >= 1.6 (``_validate_data`` was removed) - a failure users would otherwise
    only meet half-way through a discovery run."""
    try:
        import numpy as np
        from gplearn.genetic import SymbolicRegressor
    except ImportError:
        return False, "The `gplearn` package is not installed. Run `pip install -r requirements.txt` and restart the app."
    try:
        X = np.linspace(0, 1, 20).reshape(-1, 1)
        SymbolicRegressor(population_size=20, generations=1, random_state=0).fit(X, X[:, 0] ** 2)
        return True, "ok"
    except Exception as e:                                           # noqa: BLE001 - report, do not crash
        return False, (f"gplearn is installed but failed a self-test ({type(e).__name__}: {e}). This usually means an "
                       "incompatible scikit-learn; try `pip install 'scikit-learn<1.6'` and restart the app.")


def gp_available():
    return gp_status()[0]


def show_video(container, path, caption=None):
    """Display ``path`` in ``container`` (st or a column) as a browser-playable H.264 stream.

    Converted copies are cached under ``WORKSPACE/video_cache``. Never fails silently: a missing
    file or conversion error is reported with the file name and reason. Returns True if shown.
    """
    if not path:
        container.warning("No video is stored for this experiment (e.g. it was imported from a CSV).")
        return False
    try:
        with st.spinner("Preparing video …"):
            playable = _playable(str(path), str(WORKSPACE))
        container.video(playable.read_bytes(), format="video/mp4")
        if caption:
            container.caption(caption)
        return True
    except V.VideoError as e:
        container.error(f"Video cannot be played: {e}")
    except OSError as e:
        container.error(f"Video file could not be read: {path} ({e})")
    return False


@st.cache_data(show_spinner=False)
def _playable_cached(path, workspace, mtime):
    return str(V.playable_path(path, workspace))


def _playable(path, workspace):
    p = Path(path)
    mtime = p.stat().st_mtime if p.exists() else 0.0
    return Path(_playable_cached(path, workspace, mtime))
