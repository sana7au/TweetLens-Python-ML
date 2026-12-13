"""Tests for src/export.py, the download buttons and pages/8_About_and_Help.py (module M18, TC23)."""

import io
import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config, export
from src.trends import run_pipeline, write_edge_files
from src.validators import load_and_validate

UPLOAD_PAGE = str(config.ROOT_DIR / "pages" / "1_Upload_and_Analyze.py")
DASHBOARD_PAGE = str(config.ROOT_DIR / "pages" / "2_Sentiment_Dashboard.py")
ABOUT_PAGE = str(config.ROOT_DIR / "pages" / "8_About_and_Help.py")
TIMEOUT = 90

SENT = config.SENTIMENT_COLUMN
CONF = config.CONFIDENCE_COLUMN


def make_labeled() -> pd.DataFrame:
    """3 predicted tweets with original columns, internal columns and model output."""
    return pd.DataFrame(
        {
            "tweet_id": [1, 2, 3],
            "text": ["@united thanks!", "=SUM(1,2) free money", "Delayed again, café"],
            "likes": [5, 0, 2],
            "reposts": [1, 0, 0],
            "created_at": pd.to_datetime(["2026-11-02 08:00:00", None, "2026-11-03 10:30:00"], utc=True),
            "hashtags": ["", "", "delayed"],
            "clean_text": ["thanks!", "sum 1 2 free money", "delayed again caf"],
            SENT: ["positive", "neutral", "negative"],
            CONF: [0.91234567, 0.5, 0.8],
            "prob_negative": [0.05, 0.2, 0.8],
            "prob_neutral": [0.04, 0.5, 0.1],
            "prob_positive": [0.91234567, 0.3, 0.1],
        }
    )


def read_back(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", keep_default_na=False)


# ---------------------------------------------------------------------------
# Results download (TC23)
# ---------------------------------------------------------------------------
def test_tc23_download_has_original_columns_then_sentiment_and_confidence():
    table = export.results_table(make_labeled())
    assert table.columns.tolist() == [
        "tweet_id", "text", "likes", "reposts", "created_at",
        "sentiment", "confidence", "prob_negative", "prob_neutral", "prob_positive",
    ]
    assert len(table) == 3


def test_internal_columns_are_left_out():
    table = export.results_table(make_labeled())
    for column in config.EXPORT_HELPER_COLUMNS:
        assert column not in table.columns


def test_probabilities_can_be_left_out():
    table = export.results_table(make_labeled(), include_probabilities=False)
    assert table.columns.tolist() == ["tweet_id", "text", "likes", "reposts", "created_at", "sentiment", "confidence"]


def test_dates_are_written_as_text_and_missing_dates_as_empty_cells():
    table = export.results_table(make_labeled())
    assert table["created_at"].tolist() == ["2026-11-02 08:00:00", "", "2026-11-03 10:30:00"]


def test_numbers_are_kept_and_rounded():
    table = export.results_table(make_labeled())
    assert table["likes"].tolist() == [5, 0, 2]
    assert table[CONF].tolist() == [0.9123, 0.5, 0.8]
    assert table[SENT].tolist() == ["positive", "neutral", "negative"]


def test_formula_like_text_is_neutralized_but_mentions_are_kept():
    table = export.results_table(make_labeled())
    assert table["text"].iloc[0] == "@united thanks!"
    assert table["text"].iloc[1] == "'=SUM(1,2) free money"
    for start in ("+1 free", "-5 degrees", "\tTabbed"):
        frame = make_labeled().iloc[:1].copy()
        frame["text"] = start
        assert export.results_table(frame)["text"].iloc[0] == "'" + start


def test_csv_bytes_have_a_bom_and_survive_a_roundtrip():
    data = export.results_csv_bytes(make_labeled())
    assert data.startswith(b"\xef\xbb\xbf")

    table = read_back(data)
    assert len(table) == 3
    assert table["text"].iloc[2] == "Delayed again, café"  # comma and accent are kept
    assert table["sentiment"].tolist() == ["positive", "neutral", "negative"]


def test_exported_file_can_be_uploaded_again():
    df, report = load_and_validate(export.results_csv_bytes(make_labeled()))
    assert len(df) == 3
    assert report["has_likes"] and report["has_reposts"] and report["has_dates"]
    assert report["valid_dates"] == 2
    assert report["invalid_dates"] == 1


def test_empty_table_gives_a_header_only_file():
    data = export.results_csv_bytes(make_labeled().iloc[0:0])
    table = read_back(data)
    assert len(table) == 0
    assert "sentiment" in table.columns


def test_export_needs_the_prediction_columns():
    with pytest.raises(KeyError):
        export.results_table(pd.DataFrame({"text": ["a"]}))
    with pytest.raises(KeyError):
        export.results_table(pd.DataFrame({"text": ["a"], SENT: ["neutral"]}))


def test_export_does_not_modify_the_input_table():
    df = make_labeled()
    df.index = [7, 8, 9]
    before = df.copy()
    export.results_table(df)
    assert df.equals(before)
    assert df.index.tolist() == [7, 8, 9]


@pytest.mark.parametrize(
    ("name", "filtered", "expected"),
    [
        ("sample_tweets.csv", False, "sample_tweets_tweetlens_results.csv"),
        ("sample_tweets.csv", True, "sample_tweets_filtered_tweetlens_results.csv"),
        ("my tweets (1).csv", False, "my_tweets_1_tweetlens_results.csv"),
        (None, False, "tweets_tweetlens_results.csv"),
        ("", True, "tweets_filtered_tweetlens_results.csv"),
    ],
)
def test_download_file_names_are_safe(name, filtered, expected):
    assert export.results_filename(name, filtered) == expected


# ---------------------------------------------------------------------------
# Template (FR-31)
# ---------------------------------------------------------------------------
def test_template_has_the_expected_headers_and_three_rows():
    data = export.build_template_csv()
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.decode("utf-8-sig").splitlines()[0] == "text,likes,reposts,created_at,tweet_id"
    assert len(read_back(data)) == 3


def test_template_passes_the_validator_without_problems():
    df, report = load_and_validate(export.build_template_csv())
    assert len(df) == 3
    assert report["has_likes"] and report["has_reposts"] and report["has_dates"]
    assert report["invalid_likes"] == 0
    assert report["invalid_reposts"] == 0
    assert report["invalid_dates"] == 0
    assert set(report["mapped_columns"]) == set(config.ACCEPTED_HEADERS)


# ---------------------------------------------------------------------------
# About and Help page
# ---------------------------------------------------------------------------
def open_about() -> AppTest:
    return AppTest.from_file(ABOUT_PAGE, default_timeout=TIMEOUT).run()


def page_text(app: AppTest) -> str:
    return " ".join(element.value for element in app.markdown)


def test_about_page_runs_without_data_and_has_the_template_download():
    app = open_about()
    assert not app.exception
    assert not app.error
    assert len(app.get("download_button")) == 1
    assert app.session_state["results"] is None


def test_about_page_lists_the_csv_format():
    app = open_about()
    table = next(frame.value for frame in app.dataframe if "Accepted header names" in frame.value.columns)
    assert table["Standard column"].tolist() == list(config.ACCEPTED_HEADERS)
    assert table["Required"].tolist() == ["Yes", "No", "No", "No", "No"]
    assert "full_text" in table["Accepted header names"].iloc[0]


def test_about_page_shows_team_course_and_limits():
    text = page_text(open_about())
    for name, registration in config.PROJECT_TEAM:
        assert f"{name} ({registration})" in text
    assert config.PROJECT_INFO["Instructor"] in text
    assert config.PROJECT_INFO["Class"] in text
    assert "not platform-wide trends" in text
    assert "not representative of all Twitter/X users" in text
    assert f"{config.MAX_UPLOAD_MB} MB" in text
    assert any("analyzed sample only" in caption.value for caption in open_about().caption)  # footer note


def test_repository_placeholder_shows_a_note_and_a_real_link_is_shown(monkeypatch):
    monkeypatch.setattr(config, "REPO_URL", "https://github.com/<your-username>/tweetlens-ai")
    app = open_about()
    assert any("REPO_URL" in caption.value for caption in app.caption)

    monkeypatch.setattr(config, "REPO_URL", "https://github.com/demo/tweetlens-ai")
    assert "https://github.com/demo/tweetlens-ai" in page_text(open_about())


def test_model_line_shows_saved_metrics_or_a_waiting_note(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "missing.json")
    app = open_about()
    assert not app.exception
    assert any("after the models have been trained" in caption.value for caption in app.caption)


# ---------------------------------------------------------------------------
# Download buttons on the other pages
# ---------------------------------------------------------------------------
def make_results(labeled: pd.DataFrame) -> dict:
    return {"ok": True, "labeled": labeled, "summary": {"rows_out": len(labeled)}, "model_name": config.DEFAULT_MODEL}


def test_dashboard_has_a_download_button_that_disappears_when_nothing_matches():
    app = AppTest.from_file(DASHBOARD_PAGE, default_timeout=TIMEOUT)
    app.session_state["results"] = make_results(make_labeled())
    app.session_state["source_name"] = "demo.csv"
    app.run()
    assert not app.exception
    assert len(app.get("download_button")) == 1

    app.sidebar.text_input(key="flt_keyword_0").input("zzzzz").run()
    assert not app.exception
    assert len(app.get("download_button")) == 0


needs_artifacts = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists() and config.SAMPLE_DATA_PATH.exists()),
    reason="run python -m src.train and python -m src.trends first",
)


@needs_artifacts
def test_upload_page_offers_the_download_only_after_loading_data():
    app = AppTest.from_file(UPLOAD_PAGE, default_timeout=TIMEOUT).run()
    assert len(app.get("download_button")) == 0

    app = app.button(key="use_sample").click().run()
    assert not app.exception
    assert len(app.get("download_button")) == 1


@needs_artifacts
@pytest.mark.parametrize(
    ("name", "error_expected"),
    [
        ("edge_empty.csv", True),
        ("edge_no_text_column.csv", True),
        ("edge_no_engagement.csv", False),
        ("edge_invalid_dates.csv", False),
    ],
)
def test_all_four_edge_files_show_friendly_messages_on_the_upload_page(tmp_path, monkeypatch, name, error_expected):
    path = {p.name: p for p in write_edge_files(tmp_path)}[name]
    monkeypatch.setattr(config, "SAMPLE_DATA_PATH", path)

    app = AppTest.from_file(UPLOAD_PAGE, default_timeout=TIMEOUT).run()
    app = app.button(key="use_sample").click().run()
    assert not app.exception  # never a traceback
    assert bool(app.error) is error_expected
    assert len(app.get("download_button")) == (0 if error_expected else 1)


@needs_artifacts
def test_tc23_real_sample_download_has_original_columns_plus_sentiment_and_confidence():
    result = run_pipeline(config.SAMPLE_DATA_PATH)
    assert result["ok"] is True

    table = read_back(export.results_csv_bytes(result["labeled"]))
    assert table.columns.tolist()[:5] == ["tweet_id", "text", "likes", "reposts", "created_at"]
    assert {"sentiment", "confidence"} <= set(table.columns)
    assert len(table) == result["summary"]["rows_out"]
    assert set(table["sentiment"]) <= set(config.CLASS_ORDER)
    assert table["confidence"].between(0, 1).all()
    assert "clean_text" not in table.columns