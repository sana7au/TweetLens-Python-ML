"""Tests for pages/1_Upload_and_Analyze.py and the cached loaders in src/theme.py (module M14)."""

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.trends import write_edge_files

PAGE = str(config.ROOT_DIR / config.PAGE_FILE_UPLOAD) if hasattr(config, "PAGE_FILE_UPLOAD") else str(
    config.ROOT_DIR / "pages" / "1_Upload_and_Analyze.py"
)
TIMEOUT = 90

needs_artifacts = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists() and config.SAMPLE_DATA_PATH.exists()),
    reason="run python -m src.train and python -m src.trends first",
)


def open_page() -> AppTest:
    return AppTest.from_file(PAGE, default_timeout=TIMEOUT)


def load_sample(app: AppTest) -> AppTest:
    return app.button(key="use_sample").click().run()


# ---------------------------------------------------------------------------
# Page behaviour
# ---------------------------------------------------------------------------
@needs_artifacts
def test_page_starts_empty_with_a_friendly_message():
    app = open_page().run()
    assert not app.exception
    assert not app.error
    assert any("No data loaded yet" in info.value for info in app.info)
    assert app.button(key="use_sample").label == "Use sample data"
    assert app.session_state["results"] is None


@needs_artifacts
def test_sample_button_stores_results_in_session_state():
    app = load_sample(open_page().run())
    assert not app.exception
    assert not app.error

    results = app.session_state["results"]
    assert results["ok"] is True
    assert results["model_name"] == config.DEFAULT_MODEL
    rows = results["summary"]["rows_out"]
    assert 0 < rows <= config.SAMPLE_ROWS
    assert len(results["labeled"]) == rows
    assert set(results["labeled"][config.SENTIMENT_COLUMN]) <= set(config.CLASS_ORDER)

    assert app.session_state["source_name"] == config.SAMPLE_DATA_PATH.name
    assert app.session_state["source_id"] == "sample"
    assert app.session_state["is_sample"] is True
    assert app.session_state["uploader_key"] == 1  # the uploader is emptied after the sample is loaded

    assert any(config.SAMPLE_DATA_PATH.name in success.value for success in app.success)
    html = " ".join(markdown.value for markdown in app.markdown)
    for label in ("Rows in", "Duplicates", "Rows analyzed"):
        assert label in html


@needs_artifacts
def test_home_page_request_loads_the_sample_automatically():
    app = open_page()
    app.session_state["load_sample_requested"] = True
    app.run()

    assert not app.exception
    assert app.session_state["results"]["ok"] is True
    assert app.session_state["load_sample_requested"] is False


@needs_artifacts
def test_tc05_file_without_text_column_shows_a_friendly_message(tmp_path, monkeypatch):
    bad = {p.name: p for p in write_edge_files(tmp_path)}["edge_no_text_column.csv"]
    monkeypatch.setattr(config, "SAMPLE_DATA_PATH", bad)

    app = load_sample(open_page().run())
    assert not app.exception  # no traceback
    assert len(app.error) == 1
    message = app.error[0].value
    assert "No text column found" in message
    for name in ("text", "tweet", "content", "full_text"):
        assert name in message
    assert app.session_state["results"] is None


@needs_artifacts
def test_empty_file_shows_a_friendly_message(tmp_path, monkeypatch):
    bad = {p.name: p for p in write_edge_files(tmp_path)}["edge_empty.csv"]
    monkeypatch.setattr(config, "SAMPLE_DATA_PATH", bad)

    app = load_sample(open_page().run())
    assert not app.exception
    assert "empty" in app.error[0].value.lower()
    assert app.session_state["results"] is None


@needs_artifacts
def test_file_without_engagement_columns_is_analyzed_with_a_note(tmp_path, monkeypatch):
    ok = {p.name: p for p in write_edge_files(tmp_path)}["edge_no_engagement.csv"]
    monkeypatch.setattr(config, "SAMPLE_DATA_PATH", ok)

    app = load_sample(open_page().run())
    assert not app.exception
    assert not app.error
    assert app.session_state["results"]["summary"]["rows_out"] == 8
    assert any("No likes column" in info.value for info in app.info)


@pytest.mark.skipif(not config.KNN_PATH.exists(), reason="run python -m src.train first (KNN file is local only)")
@needs_artifacts
def test_changing_the_model_analyzes_the_sample_again():
    app = load_sample(open_page().run())
    assert app.session_state["results"]["model_name"] == "Logistic Regression"

    app.selectbox(key="model_picker").select("KNN").run()
    assert not app.exception
    assert app.session_state["model_name"] == "KNN"
    assert app.session_state["results"]["model_name"] == "KNN"


@needs_artifacts
def test_clear_button_forgets_the_data():
    app = load_sample(open_page().run())
    assert app.session_state["results"] is not None

    app.button(key="clear_results").click().run()
    assert not app.exception
    assert app.session_state["results"] is None
    assert app.session_state["source_id"] is None
    assert any("No data loaded yet" in info.value for info in app.info)


def test_page_stops_with_a_message_when_the_model_files_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTORIZER_PATH", tmp_path / "missing_vectorizer.joblib")

    app = open_page().run()
    assert not app.exception
    assert len(app.error) == 1
    assert "python -m src.train" in app.error[0].value
    assert len(app.button) == 0  # the page stopped before drawing the controls


# ---------------------------------------------------------------------------
# Cached loaders and session helpers (run inside Streamlit's test runner)
# ---------------------------------------------------------------------------
def _analysis_script():
    import streamlit as st

    from src import config, theme

    data = config.SAMPLE_DATA_PATH.read_bytes()
    first = theme.analyze_bytes(data, config.DEFAULT_MODEL)
    second = theme.analyze_bytes(data, config.DEFAULT_MODEL)
    bad = theme.analyze_bytes(b"id,comment\n1,hello\n", config.DEFAULT_MODEL)

    st.session_state["ok"] = bool(first["ok"] and second["ok"])
    st.session_state["same"] = first["summary"] == second["summary"]
    st.session_state["seconds"] = first["seconds"]
    st.session_state["bad_ok"] = bad["ok"]
    st.session_state["bad_error"] = bad["error"]

    _, model = theme.load_artifacts(config.DEFAULT_MODEL)
    st.session_state["model_cached"] = theme.load_artifacts(config.DEFAULT_MODEL)[1] is model


@needs_artifacts
def test_cached_analysis_and_model_loader():
    app = AppTest.from_function(_analysis_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert app.session_state["ok"] is True
    assert app.session_state["same"] is True
    assert app.session_state["seconds"] > 0
    assert app.session_state["bad_ok"] is False
    assert "No text column found" in app.session_state["bad_error"]
    assert app.session_state["model_cached"] is True


def _source_script():
    import streamlit as st

    from src import theme

    theme.init_state()
    theme.set_results({"summary": {"rows_out": 1}}, "a.csv", source_id="upload:a.csv:5")
    st.session_state["stored"] = st.session_state["source_id"]
    theme.clear_results()
    st.session_state["after"] = st.session_state["source_id"]


def test_source_id_is_stored_and_cleared():
    app = AppTest.from_function(_source_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert app.session_state["stored"] == "upload:a.csv:5"
    assert app.session_state["after"] is None