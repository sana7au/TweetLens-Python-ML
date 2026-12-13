"""Tests for src/dashboard.py and pages/2_Sentiment_Dashboard.py (TC19 and TC20, module M15)."""

import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config, dashboard

PAGE = str(config.ROOT_DIR / "pages" / "2_Sentiment_Dashboard.py")
TIMEOUT = 60

TEXT = config.TEXT_COLUMN
CLEAN = config.CLEAN_TEXT_COLUMN
SENT = config.SENTIMENT_COLUMN
CONF = config.CONFIDENCE_COLUMN


def make_labeled() -> pd.DataFrame:
    """6 predicted tweets with known values: 2 negative, 2 neutral, 2 positive."""
    texts = [
        "Great flight thanks!!",
        "Delayed again #fail",
        "Where is my bag?",
        "Thanks for the help",
        "Worst service ever",
        "What gate is it?",
    ]
    return pd.DataFrame(
        {
            "tweet_id": range(1, 7),
            TEXT: texts,
            CLEAN: [t.lower() for t in texts],
            SENT: ["positive", "negative", "neutral", "positive", "negative", "neutral"],
            CONF: [0.9, 0.8, 0.5, 0.7, 0.95, 0.4],
        }
    )


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def test_no_filters_keeps_all_rows():
    df = make_labeled()
    assert len(dashboard.filter_tweets(df)) == 6
    assert len(dashboard.filter_tweets(df, sentiments=None, keyword="")) == 6


def test_sentiment_filter():
    out = dashboard.filter_tweets(make_labeled(), sentiments=["negative"])
    assert out[SENT].tolist() == ["negative", "negative"]
    both = dashboard.filter_tweets(make_labeled(), sentiments=["negative", "neutral"])
    assert len(both) == 4


def test_empty_sentiment_selection_gives_no_rows():
    assert dashboard.filter_tweets(make_labeled(), sentiments=[]).empty


def test_confidence_range_is_inclusive_and_order_insensitive():
    df = make_labeled()
    inside = dashboard.filter_tweets(df, confidence_range=(0.5, 0.8))
    assert sorted(inside[CONF]) == [0.5, 0.7, 0.8]  # both ends included
    swapped = dashboard.filter_tweets(df, confidence_range=(0.8, 0.5))
    assert sorted(swapped[CONF]) == [0.5, 0.7, 0.8]
    assert len(dashboard.filter_tweets(df, confidence_range=(0.0, 1.0))) == 6


def test_keyword_is_case_insensitive_and_trimmed():
    out = dashboard.filter_tweets(make_labeled(), keyword="  THANKS ")
    assert out[TEXT].tolist() == ["Great flight thanks!!", "Thanks for the help"]


def test_keyword_is_matched_literally_not_as_a_pattern():
    df = make_labeled()
    assert dashboard.filter_tweets(df, keyword="?")[TEXT].tolist() == ["Where is my bag?", "What gate is it?"]
    assert dashboard.filter_tweets(df, keyword="(").empty  # no regex error
    assert len(dashboard.filter_tweets(df, keyword=".*")) == 0


def test_keyword_uses_clean_text_when_text_column_is_missing():
    df = make_labeled().drop(columns=[TEXT])
    assert len(dashboard.filter_tweets(df, keyword="delayed")) == 1


def test_filters_combine_with_and():
    out = dashboard.filter_tweets(
        make_labeled(), sentiments=["positive", "negative"], confidence_range=(0.75, 1.0), keyword="great"
    )
    assert out["tweet_id"].tolist() == [1]


def test_filter_resets_the_index_and_does_not_modify_the_input():
    df = make_labeled()
    df.index = [10, 11, 12, 13, 14, 15]
    out = dashboard.filter_tweets(df, sentiments=["neutral"])
    assert out.index.tolist() == [0, 1]
    assert df.index.tolist() == [10, 11, 12, 13, 14, 15]
    assert len(df) == 6


def test_filter_needs_the_prediction_columns():
    with pytest.raises(KeyError):
        dashboard.filter_tweets(pd.DataFrame({TEXT: ["a"]}))
    with pytest.raises(KeyError):
        dashboard.filter_tweets(pd.DataFrame({SENT: ["neutral"]}))
    with pytest.raises(KeyError):  # keyword needs a text column
        dashboard.filter_tweets(pd.DataFrame({SENT: ["neutral"], CONF: [0.5]}), keyword="a")


# ---------------------------------------------------------------------------
# Percentages, summary and KPIs (TC19 logic)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "counts",
    [[1, 1, 1], [2, 2, 2], [7, 3, 1], [123, 456, 789], [1, 0, 0], [5, 5, 0], [999, 1, 1], [13, 29, 58]],
)
def test_tc19_percentages_always_total_100(counts):
    result = dashboard.percentages(counts)
    assert sum(result) == pytest.approx(100.0, abs=1e-9)
    assert all(value >= 0 for value in result)


def test_percentages_known_values():
    assert dashboard.percentages([1, 1, 1]) == [33.4, 33.3, 33.3]
    assert dashboard.percentages([5, 0, 0]) == [100.0, 0.0, 0.0]
    assert dashboard.percentages([1, 1, 2]) == [25.0, 25.0, 50.0]
    assert dashboard.percentages([0, 0, 0]) == [0.0, 0.0, 0.0]


def test_sentiment_summary_has_all_three_classes_in_order():
    summary = dashboard.sentiment_summary(make_labeled())
    assert summary["sentiment"].tolist() == config.CLASS_ORDER
    assert summary["count"].tolist() == [2, 2, 2]
    assert summary["percent"].sum() == pytest.approx(100.0)

    only_negative = dashboard.sentiment_summary(make_labeled().query("sentiment == 'negative'"))
    assert only_negative["count"].tolist() == [2, 0, 0]
    assert only_negative["percent"].tolist() == [100.0, 0.0, 0.0]


def test_sentiment_summary_of_an_empty_table_is_zero():
    summary = dashboard.sentiment_summary(pd.DataFrame({SENT: []}))
    assert summary["count"].tolist() == [0, 0, 0]
    assert summary["percent"].tolist() == [0.0, 0.0, 0.0]


def test_kpis_equal_hand_calculation():
    k = dashboard.kpis(make_labeled())
    assert k["total"] == 6
    assert k["counts"] == {"negative": 2, "neutral": 2, "positive": 2}
    assert sum(k["percents"].values()) == pytest.approx(100.0)
    assert k["mean_confidence"] == pytest.approx(4.25 / 6, abs=1e-4)
    assert k["median_confidence"] == pytest.approx(0.75)
    assert k["low_confidence_pct"] == 16.7  # only 0.4 is below 0.5


def test_kpis_of_an_empty_table_do_not_crash():
    k = dashboard.kpis(make_labeled().iloc[0:0])
    assert k["total"] == 0
    assert k["counts"] == {"negative": 0, "neutral": 0, "positive": 0}
    assert (k["mean_confidence"], k["median_confidence"], k["low_confidence_pct"]) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Tweet table
# ---------------------------------------------------------------------------
def test_table_view_columns_and_original_order():
    table, matching = dashboard.table_view(make_labeled())
    assert list(table.columns) == [TEXT, SENT, CONF]
    assert matching == 6
    assert table[TEXT].iloc[0] == "Great flight thanks!!"


def test_table_view_sorts_by_confidence():
    high, _ = dashboard.table_view(make_labeled(), config.TABLE_SORT_OPTIONS[1])
    low, _ = dashboard.table_view(make_labeled(), config.TABLE_SORT_OPTIONS[2])
    assert high[CONF].tolist() == [0.95, 0.9, 0.8, 0.7, 0.5, 0.4]
    assert low[CONF].tolist() == [0.4, 0.5, 0.7, 0.8, 0.9, 0.95]


def test_table_view_limit_and_matching_count():
    table, matching = dashboard.table_view(make_labeled(), max_rows=2)
    assert len(table) == 2
    assert matching == 6


def test_table_view_falls_back_to_clean_text_and_rejects_unknown_sort():
    table, _ = dashboard.table_view(make_labeled().drop(columns=[TEXT]))
    assert table[TEXT].iloc[0] == "great flight thanks!!"
    with pytest.raises(ValueError, match="Unknown sort"):
        dashboard.table_view(make_labeled(), "Random")
    with pytest.raises(KeyError):
        dashboard.table_view(make_labeled().drop(columns=[TEXT, CLEAN]))


def test_dashboard_constants_are_sensible():
    assert config.DASHBOARD_TABLE_ROWS > 0
    assert config.DEFAULT_CONFIDENCE_RANGE == (0.0, 1.0)
    assert len(config.TABLE_SORT_OPTIONS) == 3
    assert 0 < config.LOW_CONFIDENCE_LIMIT < 1


# ---------------------------------------------------------------------------
# Page (Streamlit test runner)
# ---------------------------------------------------------------------------
def make_results(labeled: pd.DataFrame) -> dict:
    return {
        "ok": True,
        "labeled": labeled,
        "summary": {"rows_out": len(labeled)},
        "model_name": config.DEFAULT_MODEL,
    }


def open_page(labeled: pd.DataFrame | None = None) -> AppTest:
    app = AppTest.from_file(PAGE, default_timeout=TIMEOUT)
    if labeled is not None:
        app.session_state["results"] = make_results(labeled)
        app.session_state["source_name"] = "demo.csv"
    return app.run()


def kpi_values(app: AppTest) -> dict:
    html = " ".join(element.value for element in app.markdown)
    pairs = re.findall(r'tl-kpi-label">([^<]+)</div><div class="tl-kpi-value">([^<]+)</div>', html)
    return dict(pairs)


def percent_total(values: dict) -> float:
    return sum(float(values[name].rstrip("%")) for name in ("Positive", "Neutral", "Negative"))


def test_page_without_data_shows_a_friendly_message():
    app = open_page()
    assert not app.exception
    assert any("No data has been analyzed yet" in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_tc19_kpi_counts_equal_row_count_and_percentages_total_100():
    app = open_page(make_labeled())
    assert not app.exception
    values = kpi_values(app)
    assert values["Tweets"] == "6"
    assert percent_total(values) == pytest.approx(100.0, abs=0.05)
    assert values["Negative"] == "33.4%"
    assert values["Neutral"] == "33.3%"
    assert values["Positive"] == "33.3%"


def test_page_draws_two_charts_and_the_full_table():
    app = open_page(make_labeled())
    assert len(app.get("plotly_chart")) == 2
    table = app.dataframe[0].value
    assert len(table) == 6
    assert list(table.columns) == [TEXT, SENT, CONF]


def test_tc20_sentiment_filter_updates_cards_and_table():
    app = open_page(make_labeled())
    app.sidebar.multiselect(key="flt_sentiments_0").set_value(["negative"]).run()
    assert not app.exception

    values = kpi_values(app)
    assert values["Tweets"] == "2"
    assert values["Negative"] == "100.0%"
    assert values["Positive"] == "0.0%"
    assert set(app.dataframe[0].value[SENT]) == {"negative"}


def test_tc20_keyword_filter_updates_cards_and_table():
    app = open_page(make_labeled())
    app.sidebar.text_input(key="flt_keyword_0").input("thanks").run()
    assert not app.exception

    assert kpi_values(app)["Tweets"] == "2"
    table = app.dataframe[0].value
    assert len(table) == 2
    assert table[TEXT].str.lower().str.contains("thanks").all()


def test_confidence_slider_filters_the_data():
    app = open_page(make_labeled())
    app.sidebar.slider(key="flt_confidence_0").set_range(0.6, 1.0).run()
    assert not app.exception
    assert kpi_values(app)["Tweets"] == "4"
    assert (app.dataframe[0].value[CONF] >= 0.6).all()


def test_no_matching_tweets_shows_a_message_and_no_charts():
    app = open_page(make_labeled())
    app.sidebar.text_input(key="flt_keyword_0").input("zzzzz").run()
    assert not app.exception
    assert any(config.NO_MATCH_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_reset_button_restores_the_filters():
    app = open_page(make_labeled())
    app.sidebar.text_input(key="flt_keyword_0").input("thanks").run()
    assert kpi_values(app)["Tweets"] == "2"

    app.sidebar.button(key="reset_filters").click().run()
    assert not app.exception
    assert app.session_state["filter_version"] == 1
    assert kpi_values(app)["Tweets"] == "6"
    assert app.sidebar.text_input(key="flt_keyword_1").value == ""


def test_sort_option_reorders_the_table():
    app = open_page(make_labeled())
    app.selectbox(key="table_sort").select(config.TABLE_SORT_OPTIONS[1]).run()
    assert not app.exception
    assert app.dataframe[0].value[CONF].iloc[0] == 0.95


needs_artifacts = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists() and config.SAMPLE_DATA_PATH.exists()),
    reason="run python -m src.train and python -m src.trends first",
)


@needs_artifacts
def test_tc19_and_tc20_on_the_real_sample_file():
    from src.trends import run_pipeline

    result = run_pipeline(config.SAMPLE_DATA_PATH)
    assert result["ok"] is True
    labeled = result["labeled"]
    result["model_name"] = config.DEFAULT_MODEL

    app = AppTest.from_file(PAGE, default_timeout=TIMEOUT)
    app.session_state["results"] = result
    app.run()
    assert not app.exception

    values = kpi_values(app)
    assert values["Tweets"] == f"{len(labeled):,}"  # TC19: KPI count equals the row count
    assert percent_total(values) == pytest.approx(100.0, abs=0.05)

    app.sidebar.multiselect(key="flt_sentiments_0").set_value(["negative"]).run()
    expected = int((labeled[SENT] == "negative").sum())  # TC20: counts are correct
    if expected:
        assert kpi_values(app)["Tweets"] == f"{expected:,}"
    else:
        assert any(config.NO_MATCH_MESSAGE in info.value for info in app.info)