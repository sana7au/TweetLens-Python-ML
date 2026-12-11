"""Tests for src/theme.py, .streamlit/config.toml and the page shells (module M13)."""

import re
import tomllib
from pathlib import Path

import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from src import config, theme

TIMEOUT = 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def luminance(hex_color: str) -> float:
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first: str, second: str) -> float:
    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# Palette and colors (Section 9.1)
# ---------------------------------------------------------------------------
def test_palette_values_are_valid_hex_colors():
    for name, value in theme.PALETTE.items():
        assert re.fullmatch(r"#[0-9A-Fa-f]{6}", value), name


def test_palette_matches_section_9_1_of_the_plan():
    assert theme.PALETTE == {
        "black": "#121212",
        "charcoal": "#262220",
        "gray": "#8A8A8A",
        "light_gray": "#D9D4CF",
        "brown": "#A5673F",
        "caramel": "#C68B59",
        "skin": "#F2D3B8",
        "cream": "#F5EBE0",
    }


def test_sentiment_colors_follow_the_plan():
    assert theme.SENTIMENT_COLORS == {"positive": "#F2D3B8", "neutral": "#8A8A8A", "negative": "#A5673F"}
    assert set(theme.SENTIMENT_COLORS) == set(config.CLASS_ORDER)
    assert len(set(theme.SENTIMENT_COLORS.values())) == 3


def test_sentiment_color_list_uses_gray_for_unknown_labels():
    assert theme.sentiment_color_list(["positive", "negative", "other"]) == [theme.SKIN, theme.BROWN, theme.GRAY]
    assert theme.sentiment_color_list([]) == []


def test_cream_text_is_readable_on_black_and_charcoal():
    assert contrast(theme.CREAM, theme.BLACK) >= 7
    assert contrast(theme.CREAM, theme.CHARCOAL) >= 7
    assert contrast(theme.LIGHT_GRAY, theme.CHARCOAL) >= 7


def test_sentiment_colors_are_visible_on_the_chart_background():
    for label, color in theme.SENTIMENT_COLORS.items():
        assert contrast(color, theme.CHARCOAL) >= 3, label
        assert contrast(color, theme.BLACK) >= 3, label


def test_black_text_is_readable_on_the_caramel_button():
    assert contrast(theme.BLACK, theme.CARAMEL) >= 4.5


# ---------------------------------------------------------------------------
# Streamlit config file
# ---------------------------------------------------------------------------
def test_streamlit_config_matches_theme_py():
    data = tomllib.loads(config.STREAMLIT_CONFIG_PATH.read_text(encoding="utf-8"))
    section = data["theme"]

    assert section["base"] == "dark"
    assert section["backgroundColor"].upper() == theme.BLACK.upper()
    assert section["secondaryBackgroundColor"].upper() == theme.CHARCOAL.upper()
    assert section["textColor"].upper() == theme.CREAM.upper()
    assert section["primaryColor"].upper() == theme.CARAMEL.upper()
    assert data["server"]["maxUploadSize"] == config.MAX_UPLOAD_MB


# ---------------------------------------------------------------------------
# CSS, cards and chart style
# ---------------------------------------------------------------------------
def test_css_uses_the_palette_and_has_no_unfilled_placeholders():
    assert "${" not in theme.CSS
    for color in (theme.CREAM, theme.CHARCOAL, theme.CARAMEL, theme.SKIN, theme.BLACK):
        assert color in theme.CSS
    assert theme.CSS.startswith("<style>") and theme.CSS.endswith("</style>")


def test_kpi_card_escapes_html():
    card = theme.kpi_card("<b>Total</b>", "1,234", note="<script>alert(1)</script>")
    assert "&lt;b&gt;Total&lt;/b&gt;" in card
    assert "&lt;script&gt;" in card
    assert "<script>" not in card
    assert "1,234" in card
    assert "<b>Total" not in card


def test_kpi_card_without_a_note_has_no_note_block():
    assert "tl-kpi-note" not in theme.kpi_card("Tweets", 10)


def test_step_card_contains_number_title_and_body():
    card = theme.step_card(2, "Analyze", "Every tweet gets a label & a score.")
    assert "STEP 2" in card
    assert "Analyze" in card
    assert "label &amp; a score" in card


def test_style_figure_applies_the_theme_and_returns_the_figure():
    fig = go.Figure(go.Bar(x=["a", "b"], y=[1, 2]))
    result = theme.style_figure(fig, height=300)

    assert result is fig
    assert fig.layout.paper_bgcolor == theme.CHARCOAL
    assert fig.layout.plot_bgcolor == theme.CHARCOAL
    assert fig.layout.font.color == theme.CREAM
    assert fig.layout.xaxis.gridcolor == theme.GRID_COLOR
    assert fig.layout.height == 300


def test_models_ready_follows_the_files(tmp_path, monkeypatch):
    vectorizer, model = tmp_path / "vectorizer.joblib", tmp_path / "logreg.joblib"
    monkeypatch.setattr(config, "VECTORIZER_PATH", vectorizer)
    monkeypatch.setattr(config, "LOGREG_PATH", model)

    assert theme.models_ready() is False
    vectorizer.write_bytes(b"x")
    assert theme.models_ready() is False
    model.write_bytes(b"x")
    assert theme.models_ready() is True


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
EXPECTED_PAGE_FILES = [
    "1_Upload_and_Analyze.py",
    "2_Sentiment_Dashboard.py",
    "3_Hashtags.py",
    "4_Engagement.py",
    "5_Time_Trends.py",
    "6_Live_Predictor.py",
    "7_Model_Performance.py",
    "8_About_and_Help.py",
]


def test_pages_registry_matches_the_plan():
    assert [Path(path).name for path, _, _ in theme.PAGES] == EXPECTED_PAGE_FILES
    assert theme.UPLOAD_PAGE == theme.PAGES[0][0]
    assert len({title for _, title, _ in theme.PAGES}) == 8
    for path, title, icon in theme.PAGES:
        assert (config.ROOT_DIR / path).is_file(), path
        assert title and icon.startswith(":material/")


@pytest.mark.parametrize("path", [path for path, _, _ in theme.PAGES])
def test_page_files_do_not_call_set_page_config(path):
    # app.py calls it once; a second call in a page would raise an error
    assert "set_page_config" not in (config.ROOT_DIR / path).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", [path for path, _, _ in theme.PAGES])
def test_every_page_runs_without_an_exception(path):
    app = AppTest.from_file(str(config.ROOT_DIR / path), default_timeout=TIMEOUT).run()
    assert not app.exception
    assert len(app.title) == 1


# ---------------------------------------------------------------------------
# Session state (run inside Streamlit's test runner)
# ---------------------------------------------------------------------------
def _defaults_script():
    import streamlit as st

    from src import theme

    st.session_state["model_name"] = "KNN"  # an existing value must be kept
    theme.init_state()


def _empty_script():
    import streamlit as st

    from src import theme

    theme.init_state()
    st.session_state["shown"] = theme.require_results()


def _results_script():
    import streamlit as st

    from src import theme

    theme.init_state()
    theme.set_results({"summary": {"rows_out": 12}}, "demo.csv", is_sample=True)
    st.session_state["shown"] = theme.require_results()
    st.session_state["has"] = theme.has_results()
    st.session_state["rows"] = theme.get_results()["summary"]["rows_out"]
    theme.clear_results()
    st.session_state["after"] = theme.has_results()


def _sidebar_script():
    from src import theme

    theme.init_state()
    theme.sidebar_status()
    theme.set_results({"summary": {"rows_out": 1234}}, "tweets.csv", is_sample=True)
    theme.sidebar_status()


def test_init_state_sets_defaults_and_keeps_existing_values():
    app = AppTest.from_function(_defaults_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    for key in theme.STATE_DEFAULTS:
        assert key in app.session_state
    assert app.session_state["model_name"] == "KNN"
    assert app.session_state["results"] is None
    assert app.session_state["is_sample"] is False
    assert app.session_state["load_sample_requested"] is False


def test_default_model_in_state_is_logistic_regression():
    assert theme.STATE_DEFAULTS["model_name"] == config.DEFAULT_MODEL == "Logistic Regression"


def test_require_results_shows_a_friendly_message_when_empty():
    app = AppTest.from_function(_empty_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert app.session_state["shown"] is False
    assert len(app.info) == 1
    assert "Upload and Analyze" in app.info[0].value


def test_results_helpers_roundtrip():
    app = AppTest.from_function(_results_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert app.session_state["shown"] is True
    assert app.session_state["has"] is True
    assert app.session_state["rows"] == 12
    assert app.session_state["after"] is False
    assert len(app.info) == 0  # no message while data is loaded


def test_sidebar_status_shows_the_data_state():
    app = AppTest.from_function(_sidebar_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    captions = [element.value for element in app.sidebar.caption]
    assert any("No data loaded yet" in text for text in captions)
    assert any("tweets.csv (1,234 tweets)" in text for text in captions)
    assert any("simulated" in text for text in captions)
    assert any("Model: Logistic Regression" in text for text in captions)