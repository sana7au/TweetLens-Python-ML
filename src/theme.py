"""Theme, shared page helpers and session state for TweetLens (module M13).

What this module holds (Section 9 and Section 13, Day 4 Hour 1 of the plan):
  1. The palette of Section 9.1 and the fixed sentiment colors
     (positive = skin, neutral = gray, negative = brown). The same colors are in
     .streamlit/config.toml; a test checks that both files agree.
  2. The list of pages (PAGES), used by app.py for the sidebar navigation.
  3. Shared style: apply_theme (CSS), style_figure (Plotly charts), page_header,
     kpi_card, step_card, footer_note, coming_soon.
  4. Session state: init_state, set_results, get_results, clear_results,
     has_results, require_results (friendly message when no data is loaded),
     request_sample_load (used by the Home page quick-start button).

Pages only call these helpers and the functions of the other src modules.
"""

from __future__ import annotations

import html
import time
from numbers import Integral
from string import Template
from typing import Any, Sequence

import streamlit as st

from src import config

# ---------------------------------------------------------------------------
# Palette (Section 9.1)
# ---------------------------------------------------------------------------
BLACK = "#121212"        # app background
CHARCOAL = "#262220"     # sidebar, cards, chart backgrounds
GRAY = "#8A8A8A"         # neutral sentiment, secondary text, gridlines
LIGHT_GRAY = "#D9D4CF"   # borders and dividers
BROWN = "#A5673F"        # negative sentiment, section accents
CARAMEL = "#C68B59"      # primary buttons, active page, sliders
SKIN = "#F2D3B8"         # positive sentiment, highlights
CREAM = "#F5EBE0"        # main text on dark background

PALETTE = {
    "black": BLACK,
    "charcoal": CHARCOAL,
    "gray": GRAY,
    "light_gray": LIGHT_GRAY,
    "brown": BROWN,
    "caramel": CARAMEL,
    "skin": SKIN,
    "cream": CREAM,
}

# Fixed everywhere in the app and in the report images
SENTIMENT_COLORS = {"positive": SKIN, "neutral": GRAY, "negative": BROWN}

GRID_COLOR = "rgba(138, 138, 138, 0.25)"

# ---------------------------------------------------------------------------
# Pages (the files of Section 8 of the plan)
# ---------------------------------------------------------------------------
HOME_ICON = ":material/home:"
UPLOAD_PAGE = "pages/1_Upload_and_Analyze.py"

# (file, sidebar title, icon)
PAGES = [
    (UPLOAD_PAGE, "Upload and Analyze", ":material/upload_file:"),
    ("pages/2_Sentiment_Dashboard.py", "Sentiment Dashboard", ":material/dashboard:"),
    ("pages/3_Hashtags.py", "Hashtags", ":material/tag:"),
    ("pages/4_Engagement.py", "Engagement", ":material/favorite:"),
    ("pages/5_Time_Trends.py", "Time Trends", ":material/show_chart:"),
    ("pages/6_Live_Predictor.py", "Live Predictor", ":material/edit_note:"),
    ("pages/7_Model_Performance.py", "Model Performance", ":material/analytics:"),
    ("pages/8_About_and_Help.py", "About and Help", ":material/help:"),
]

FOOTER_NOTE = (
    "Findings describe the analyzed sample only. 'Trending hashtags' means the most "
    "frequent hashtags in the uploaded data, not platform-wide trends."
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
_CSS_TEMPLATE = Template(
    """<style>
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; }
h1, h2, h3, h4 { color: ${CREAM}; }
h1 { border-bottom: 3px solid ${CARAMEL}; padding-bottom: 0.4rem; margin-bottom: 0.6rem; }
a, a:visited { color: ${SKIN}; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(217, 212, 207, 0.15); }
.tl-card { background: ${CHARCOAL}; border: 1px solid rgba(217, 212, 207, 0.18); border-radius: 14px; padding: 1rem 1.2rem; min-height: 8.5rem; }
.tl-kpi { min-height: 0; }
.tl-step { color: ${CARAMEL}; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em; }
.tl-card-title { color: ${CREAM}; font-size: 1.15rem; font-weight: 700; margin: 0.25rem 0 0.4rem 0; }
.tl-card-body { color: ${LIGHT_GRAY}; font-size: 0.95rem; line-height: 1.45; }
.tl-kpi-label { color: ${GRAY}; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
.tl-kpi-value { color: ${SKIN}; font-size: 2rem; font-weight: 700; line-height: 1.2; }
.tl-kpi-note { color: ${LIGHT_GRAY}; font-size: 0.8rem; }
button[kind="primary"], button[data-testid="stBaseButton-primary"] { color: ${BLACK} !important; font-weight: 600; }
button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p { color: ${BLACK} !important; }
footer { visibility: hidden; }
</style>"""
)

CSS = _CSS_TEMPLATE.substitute({name.upper(): value for name, value in PALETTE.items()})


def apply_theme() -> None:
    """Inject the shared CSS (rounded cards, headings, readable primary buttons)."""
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sentiment colors and chart style
# ---------------------------------------------------------------------------
def sentiment_color_list(labels: Sequence[str]) -> list[str]:
    """Colors for a list of sentiment labels (an unknown label gets gray)."""
    return [SENTIMENT_COLORS.get(str(label), GRAY) for label in labels]


def style_figure(fig, height: int | None = None):
    """Apply the dark theme to a Plotly figure (charcoal background, cream text) and return it."""
    fig.update_layout(
        paper_bgcolor=CHARCOAL,
        plot_bgcolor=CHARCOAL,
        font={"color": CREAM},
        colorway=[CARAMEL, SKIN, BROWN, GRAY, LIGHT_GRAY],
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        legend={"font": {"color": CREAM}},
        hoverlabel={"bgcolor": CHARCOAL, "font": {"color": CREAM}},
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=GRAY)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=GRAY)
    if height is not None:
        fig.update_layout(height=height)
    return fig


# ---------------------------------------------------------------------------
# Small HTML cards (HTML-escaped, so uploaded text can never inject markup)
# ---------------------------------------------------------------------------
def kpi_card(label: str, value: Any, note: str = "") -> str:
    """HTML of a KPI card. Render it with st.markdown(..., unsafe_allow_html=True)."""
    note_html = f'<div class="tl-kpi-note">{html.escape(str(note))}</div>' if note else ""
    return (
        '<div class="tl-card tl-kpi">'
        f'<div class="tl-kpi-label">{html.escape(str(label))}</div>'
        f'<div class="tl-kpi-value">{html.escape(str(value))}</div>'
        f"{note_html}</div>"
    )


def step_card(number: int, title: str, body: str) -> str:
    """HTML of a numbered step card used by the Home page."""
    return (
        '<div class="tl-card">'
        f'<div class="tl-step">STEP {int(number)}</div>'
        f'<div class="tl-card-title">{html.escape(title)}</div>'
        f'<div class="tl-card-body">{html.escape(body)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Page helpers
# ---------------------------------------------------------------------------
def page_header(title: str, subtitle: str | None = None) -> None:
    """Page title with an optional one-line description."""
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def footer_note() -> None:
    """Sample-only note shown at the bottom of every page (NFR-13)."""
    st.divider()
    st.caption(FOOTER_NOTE)


def coming_soon(when: str) -> None:
    """Placeholder text for a page that is built in a later hour."""
    st.info(f"This page is built in {when}. The theme and navigation are already in place.")


def models_ready() -> bool:
    """True when the vectorizer and the default (Logistic Regression) model files exist."""
    return config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists()


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
STATE_DEFAULTS: dict[str, Any] = {
    "results": None,                      # dict returned by src.trends.run_pipeline (plus model_name)
    "source_name": None,                  # file name shown in the sidebar
    "source_id": None,                    # identifies the analyzed file (name + size) or 'sample'
    "is_sample": False,                   # True when the bundled sample file is loaded
    "model_name": config.DEFAULT_MODEL,   # model chosen in the selector
    "load_sample_requested": False,       # set by the Home page, handled by Upload and Analyze
    "uploader_key": 0,                    # changed to empty the file uploader
}


def init_state() -> None:
    """Create every session-state key that does not exist yet (existing values are kept)."""
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_results(
    results: dict[str, Any],
    source_name: str,
    is_sample: bool = False,
    source_id: str | None = None,
) -> None:
    """Store the analysis results so every page can use them."""
    st.session_state["results"] = results
    st.session_state["source_name"] = source_name
    st.session_state["is_sample"] = bool(is_sample)
    st.session_state["source_id"] = source_id


def get_results() -> dict[str, Any] | None:
    """The stored analysis results, or None when nothing has been analyzed yet."""
    return st.session_state.get("results")


def clear_results() -> None:
    """Forget the stored results (the next upload starts clean)."""
    st.session_state["results"] = None
    st.session_state["source_name"] = None
    st.session_state["is_sample"] = False
    st.session_state["source_id"] = None

def has_results() -> bool:
    return get_results() is not None


def require_results() -> bool:
    """Show a friendly message and return False when no data has been analyzed yet.

    Pages 2 to 5 start with: `if not theme.require_results(): st.stop()`
    """
    if has_results():
        return True
    st.info(
        "No data has been analyzed yet. Open **Upload and Analyze** in the sidebar, "
        "then upload a CSV file or load the sample data."
    )
    return False


def request_sample_load() -> None:
    """Ask the Upload and Analyze page to analyze the bundled sample file."""
    st.session_state["load_sample_requested"] = True

# ---------------------------------------------------------------------------
# Cached loaders (plan Section 9.3: st.cache_resource for models, st.cache_data for processing)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts(model_name: str):
    """Load the vectorizer and one model once and keep them for every user and page.

    Returns (vectorizer, model). If the model name is unknown or its file is missing,
    a ValueError or FileNotFoundError with a readable message is raised.
    """
    from src import predict  # imported here so theme.py stays light for pages that need no model

    return predict.get_vectorizer(), predict.get_model(model_name)


@st.cache_data(show_spinner=False, max_entries=8)
def analyze_bytes(data: bytes, model_name: str) -> dict[str, Any]:
    """Run the whole analysis for one file and cache the result.

    The same file with the same model is processed only once. A bad file gives
    {'ok': False, 'error': message}. The processing time of the real run is stored in
    'seconds' (it is the time of the first run, not of a cache hit).
    """
    from src.trends import run_pipeline

    started = time.perf_counter()
    result = run_pipeline(data, model_name=model_name)
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result
# ---------------------------------------------------------------------------
# App setup and sidebar
# ---------------------------------------------------------------------------
def configure_app() -> None:
    """Page settings, CSS and session state. Called once, at the top of app.py."""
    st.set_page_config(
        page_title=config.APP_TITLE,
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()
    init_state()


def sidebar_status() -> None:
    """Small status block under the navigation: loaded data and selected model."""
    with st.sidebar:
        st.divider()
        results = get_results()
        if results is None:
            st.caption("No data loaded yet.")
        else:
            summary = results.get("summary", {}) if isinstance(results, dict) else {}
            rows = summary.get("rows_out")
            source = st.session_state.get("source_name") or "Uploaded file"
            label = f"{source} ({int(rows):,} tweets)" if isinstance(rows, Integral) else str(source)
            st.caption(f"Data: {label}")
            if st.session_state.get("is_sample"):
                st.caption("Sample file: likes, reposts and dates are simulated.")
        st.caption(f"Model: {st.session_state.get('model_name', config.DEFAULT_MODEL)}")