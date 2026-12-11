"""Tests for src/trends.py (TC18 of the testing plan, plus sample data and edge files)."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.trends import (
    EDGE_FILE_CONTENTS,
    analyze_trends,
    build_sample_data,
    run_pipeline,
    sentiment_over_time,
    write_edge_files,
    write_sample_data,
)
from src.validators import ValidationError, load_and_validate

CREATED = config.CREATED_AT_COLUMN
SENT = config.SENTIMENT_COLUMN


def mixed_dates() -> pd.DataFrame:
    """Valid and invalid dates mixed. Valid: rows 0, 1, 2 and 5."""
    return pd.DataFrame(
        {
            CREATED: [
                "2026-11-02 08:00:00", "2026-11-02 20:00:00", "2026-11-03 10:00:00",
                "not a date", None, "2026-11-02 12:00:00",
            ],
            SENT: ["negative", "positive", "neutral", "negative", "positive", "negative"],
        }
    )


def rows_of(table: pd.DataFrame) -> list:
    return [
        (f"{r['period']:%Y-%m-%d}", r["negative"], r["neutral"], r["positive"], r["total"])
        for r in table.to_dict("records")
    ]


# ---------------------------------------------------------------------------
# TC18 and trend behaviour
# ---------------------------------------------------------------------------
def test_tc18_valid_dates_are_grouped_and_invalid_ignored_with_a_note():
    result = analyze_trends(mixed_dates(), "day")

    assert result["available"] is True
    assert rows_of(result["table"]) == [("2026-11-02", 2, 0, 1, 3), ("2026-11-03", 0, 1, 0, 1)]
    assert result["valid_dates"] == 4
    assert result["invalid_dates"] == 2
    assert result["tweets_total"] == 6
    assert any("2 rows" in note for note in result["notes"])
    assert result["date_range"] == ("2026-11-02", "2026-11-03")
    assert result["table"]["total"].sum() == result["valid_dates"]


def test_weekly_view_groups_by_monday():
    df = pd.DataFrame(
        {
            CREATED: ["2026-11-02 08:00:00", "2026-11-08 23:00:00", "2026-11-09 01:00:00"],  # Mon, Sun, Mon
            SENT: ["negative", "positive", "neutral"],
        }
    )
    table = sentiment_over_time(df, "week")
    assert rows_of(table) == [("2026-11-02", 1, 0, 1, 2), ("2026-11-09", 0, 1, 0, 1)]


def test_days_without_tweets_are_listed_with_zeros():
    df = pd.DataFrame({CREATED: ["2026-11-02 08:00:00", "2026-11-05 08:00:00"], SENT: ["negative", "positive"]})
    table = sentiment_over_time(df, "day")
    assert [f"{p:%Y-%m-%d}" for p in table["period"]] == ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"]
    assert table["total"].tolist() == [1, 0, 0, 1]


def test_weeks_without_tweets_are_listed_with_zeros():
    df = pd.DataFrame({CREATED: ["2026-11-02 08:00:00", "2026-11-17 08:00:00"], SENT: ["negative", "negative"]})
    table = sentiment_over_time(df, "week")
    assert table["total"].tolist() == [1, 0, 1]


def test_dates_are_converted_to_utc():
    df = pd.DataFrame({CREATED: ["2026-11-02 23:30:00 -0800"], SENT: ["negative"]})  # 07:30 UTC the next day
    assert rows_of(sentiment_over_time(df, "day")) == [("2026-11-03", 1, 0, 0, 1)]


def test_already_parsed_datetime_column_works():
    df = pd.DataFrame(
        {CREATED: pd.to_datetime(["2026-11-02 08:00:00", "2026-11-03 09:00:00"], utc=True), SENT: ["negative", "positive"]}
    )
    result = analyze_trends(df)
    assert result["valid_dates"] == 2
    assert result["table"]["total"].tolist() == [1, 1]


def test_no_date_column_gives_a_message_not_an_error():
    result = analyze_trends(pd.DataFrame({"text": ["a"], SENT: ["negative"]}))
    assert result["available"] is False
    assert result["message"] == config.NO_TIMESTAMPS_MESSAGE
    assert result["table"].empty
    assert list(result["table"].columns) == config.TREND_COLUMNS


def test_no_valid_date_gives_a_message_not_an_error():
    result = analyze_trends(pd.DataFrame({CREATED: ["bad", None], SENT: ["neutral", "neutral"]}))
    assert result["available"] is False
    assert result["message"] == config.NO_VALID_DATES_MESSAGE
    assert result["valid_dates"] == 0
    assert result["invalid_dates"] == 2
    assert sentiment_over_time(pd.DataFrame({CREATED: ["bad"], SENT: ["neutral"]})).empty


def test_unknown_frequency_and_missing_columns_raise_clear_errors():
    with pytest.raises(ValueError, match="Unknown frequency"):
        analyze_trends(mixed_dates(), "month")
    with pytest.raises(KeyError):
        sentiment_over_time(pd.DataFrame({SENT: ["negative"]}))
    with pytest.raises(KeyError):
        sentiment_over_time(pd.DataFrame({CREATED: ["2026-11-02"]}))
    with pytest.raises(KeyError):  # valid dates exist but the predictions are missing
        analyze_trends(pd.DataFrame({CREATED: ["2026-11-02 08:00:00"]}))


def test_trends_do_not_modify_the_input_table():
    df = mixed_dates()
    df.index = [10, 11, 12, 13, 14, 15]
    analyze_trends(df)
    assert df.index.tolist() == [10, 11, 12, 13, 14, 15]
    assert df[CREATED].iloc[0] == "2026-11-02 08:00:00"


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------
def make_test_df(rows: int = 500) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tweet_id": range(1000, 1000 + rows),
            config.LABEL_COLUMN: ["negative"] * rows,
            config.TEXT_COLUMN: [f"tweet number {i} about my flight #tag{i % 7}" for i in range(rows)],
        }
    )


def test_sample_data_has_the_expected_shape_and_simulated_columns():
    sample = build_sample_data(make_test_df())

    assert list(sample.columns) == ["tweet_id", "text", "likes", "reposts", "created_at"]
    assert len(sample) == config.SAMPLE_ROWS
    assert config.LABEL_COLUMN not in sample.columns  # the true label is left out
    assert sample["likes"].between(0, 200).all()
    assert (sample["reposts"] <= sample["likes"]).all()
    assert (sample["likes"] == 0).any()
    assert sample["created_at"].is_monotonic_increasing
    assert sample["created_at"].min() >= config.SAMPLE_START_DATE
    assert sample["created_at"].max() < "2026-11-23"  # start + 21 days
    assert sample["text"].str.startswith("tweet number").all()  # real texts are kept unchanged


def test_sample_data_is_reproducible_and_uses_unique_tweets():
    first = build_sample_data(make_test_df())
    second = build_sample_data(make_test_df())
    assert first.equals(second)
    assert first["tweet_id"].is_unique


def test_sample_data_uses_fewer_rows_when_the_split_is_small():
    assert len(build_sample_data(make_test_df(50))) == 50


def test_sample_file_is_written_and_passes_the_validator(tmp_path):
    sample = build_sample_data(make_test_df())
    path = write_sample_data(sample, tmp_path / "sample" / "sample_tweets.csv", tmp_path / "sample" / "NOTE.md")

    df, report = load_and_validate(path)
    assert len(df) == config.SAMPLE_ROWS
    assert report["has_likes"] and report["has_reposts"] and report["has_dates"]
    assert report["valid_dates"] == config.SAMPLE_ROWS
    assert report["invalid_dates"] == 0

    note = (tmp_path / "sample" / "NOTE.md").read_text(encoding="utf-8")
    assert "SIMULATED" in note


# ---------------------------------------------------------------------------
# Edge files
# ---------------------------------------------------------------------------
def test_four_edge_files_are_written(tmp_path):
    paths = write_edge_files(tmp_path / "data")
    assert [p.name for p in paths] == [
        "edge_empty.csv", "edge_no_text_column.csv", "edge_no_engagement.csv", "edge_invalid_dates.csv",
    ]
    assert set(EDGE_FILE_CONTENTS) == {p.name for p in paths}
    assert all(p.exists() for p in paths)
    assert paths[0].stat().st_size == 0


def test_edge_files_are_handled_by_the_validator(tmp_path):
    paths = {p.name: p for p in write_edge_files(tmp_path)}

    with pytest.raises(ValidationError, match="empty"):
        load_and_validate(paths["edge_empty.csv"])
    with pytest.raises(ValidationError, match="No text column found"):
        load_and_validate(paths["edge_no_text_column.csv"])

    _, no_engagement = load_and_validate(paths["edge_no_engagement.csv"])
    assert no_engagement["has_likes"] is False
    assert no_engagement["has_reposts"] is False
    assert no_engagement["valid_dates"] == 8

    _, invalid = load_and_validate(paths["edge_invalid_dates.csv"])
    assert invalid["valid_dates"] == 5
    assert invalid["invalid_dates"] == 3
    assert invalid["invalid_reposts"] == 1


needs_artifacts = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists()),
    reason="run python -m src.train first",
)


@needs_artifacts
def test_edge_files_run_through_the_whole_pipeline_without_a_crash(tmp_path):
    results = {p.name: run_pipeline(p) for p in write_edge_files(tmp_path)}

    assert results["edge_empty.csv"]["ok"] is False
    assert "empty" in results["edge_empty.csv"]["error"].lower()
    assert results["edge_no_text_column.csv"]["ok"] is False
    assert "No text column" in results["edge_no_text_column.csv"]["error"]

    no_engagement = results["edge_no_engagement.csv"]
    assert no_engagement["ok"] is True
    assert no_engagement["engagement"]["available"] is False
    assert no_engagement["trends"]["available"] is True
    assert no_engagement["hashtags"]["available"] is True

    invalid = results["edge_invalid_dates.csv"]
    assert invalid["ok"] is True
    assert invalid["trends"]["available"] is True
    assert invalid["trends"]["invalid_dates"] == 3
    assert invalid["engagement"]["available"] is True


@needs_artifacts
def test_pipeline_on_a_generated_sample_file(tmp_path):
    path = write_sample_data(build_sample_data(make_test_df(400)), tmp_path / "sample_tweets.csv", None)
    result = run_pipeline(path)

    assert result["ok"] is True
    assert len(result["labeled"]) == result["summary"]["rows_out"]
    assert set(result["labeled"][SENT]) <= set(config.CLASS_ORDER)
    assert result["engagement"]["metric_options"] == ["likes", "reposts", "engagement"]
    assert result["trends"]["available"] is True
    assert result["trends"]["table"]["total"].sum() == result["trends"]["valid_dates"]


@pytest.mark.skipif(not config.SAMPLE_DATA_PATH.exists(), reason="run python -m src.trends first")
def test_bundled_sample_file_is_valid():
    df, report = load_and_validate(config.SAMPLE_DATA_PATH)
    assert len(df) == config.SAMPLE_ROWS
    assert report["valid_dates"] == config.SAMPLE_ROWS
    assert report["invalid_likes"] == 0
    assert config.SAMPLE_NOTE_PATH.exists()