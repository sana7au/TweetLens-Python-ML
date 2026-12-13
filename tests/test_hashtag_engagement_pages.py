"""Tests for pages/3_Hashtags.py, pages/4_Engagement.py and sentiment_counts_for (module M16)."""

import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.hashtags import count_hashtags, sentiment_counts_for
from src.trends import run_pipeline, write_edge_files

HASHTAG_PAGE = str(config.ROOT_DIR / "pages" / "3_Hashtags.py")
ENGAGEMENT_PAGE = str(config.ROOT_DIR / "pages" / "4_Engagement.py")
TIMEOUT = 60

TEXT = config.TEXT_COLUMN
SENT = config.SENTIMENT_COLUMN


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_tagged() -> pd.DataFrame:
    """5 tweets. fail = 3 uses in 2 tweets, delayed = 2, happy = 1; 4 of 5 tweets have a hashtag."""
    return pd.DataFrame(
        {
            TEXT: ["Late #Delayed #fail", "Great #delayed", "plain tweet", "#fail #fail bad", "love it #happy"],
            SENT: ["negative", "positive", "neutral", "negative", "positive"],
        }
    )


def make_hand() -> pd.DataFrame:
    """4 tweets with known engagement: likes 10,0,5,1 | reposts 2,0,1,1 | likes + reposts 12,0,6,2."""
    return pd.DataFrame(
        {
            TEXT: ["a", "b", "c", "d"],
            "likes": [10, 0, 5, 1],
            "reposts": [2, 0, 1, 1],
            SENT: ["negative", "negative", "positive", "neutral"],
        }
    )


def open_page(path: str, labeled: pd.DataFrame | None = None) -> AppTest:
    app = AppTest.from_file(path, default_timeout=TIMEOUT)
    if labeled is not None:
        app.session_state["results"] = {
            "ok": True,
            "labeled": labeled,
            "summary": {"rows_out": len(labeled)},
            "model_name": config.DEFAULT_MODEL,
        }
        app.session_state["source_name"] = "demo.csv"
    return app.run()


def kpi_values(app: AppTest) -> dict:
    html = " ".join(element.value for element in app.markdown)
    return dict(re.findall(r'tl-kpi-label">([^<]+)</div><div class="tl-kpi-value">([^<]+)</div>', html))


# ---------------------------------------------------------------------------
# sentiment_counts_for
# ---------------------------------------------------------------------------
def test_sentiment_counts_for_follows_the_given_order_and_adds_up():
    split = sentiment_counts_for(make_tagged(), ["delayed", "fail"])
    assert split["hashtag"].tolist() == ["delayed", "fail"]
    assert list(split.columns) == ["hashtag", "negative", "neutral", "positive", "total"]

    delayed = split.iloc[0]
    assert (delayed["negative"], delayed["positive"], delayed["total"]) == (1, 1, 2)
    assert split.iloc[1]["negative"] == 3

    ranking = count_hashtags(make_tagged()).set_index("hashtag")["count"].to_dict()
    for row in split.to_dict("records"):
        assert row["total"] == ranking[row["hashtag"]]  # FR-16: stacked totals equal the counts


def test_sentiment_counts_for_unknown_hashtag_gives_zeros_and_missing_column_raises():
    split = sentiment_counts_for(make_tagged(), ["zzz"])
    assert split.iloc[0].tolist() == ["zzz", 0, 0, 0, 0]
    assert sentiment_counts_for(make_tagged(), []).empty
    with pytest.raises(KeyError):
        sentiment_counts_for(pd.DataFrame({TEXT: ["#a"]}), ["a"])


# ---------------------------------------------------------------------------
# Hashtags page
# ---------------------------------------------------------------------------
def test_hashtag_page_without_data_shows_a_friendly_message():
    app = open_page(HASHTAG_PAGE)
    assert not app.exception
    assert any("No data has been analyzed yet" in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_hashtag_page_shows_cards_two_charts_and_the_ranking():
    app = open_page(HASHTAG_PAGE, make_tagged())
    assert not app.exception

    values = kpi_values(app)
    assert values["Tweets with a hashtag"] == "4"
    assert values["Hashtag uses"] == "6"
    assert values["Unique hashtags"] == "3"

    assert len(app.get("plotly_chart")) == 2
    table = app.dataframe[0].value
    assert table["hashtag"].tolist() == ["#fail", "#delayed", "#happy"]
    assert table["count"].tolist() == [3, 2, 1]
    assert table["tweets"].tolist() == [2, 2, 1]


def test_top_n_slider_limits_the_hashtags():
    app = open_page(HASHTAG_PAGE, make_tagged())
    app.slider(key="hashtag_top_n").set_value(2).run()
    assert not app.exception
    assert app.dataframe[0].value["hashtag"].tolist() == ["#fail", "#delayed"]
    assert len(app.get("plotly_chart")) == 2


def test_hashtag_search_filters_the_ranking_and_ignores_case_and_hash_sign():
    app = open_page(HASHTAG_PAGE, make_tagged())
    app.text_input(key="hashtag_search").input("#DEL").run()
    assert not app.exception
    assert app.dataframe[0].value["hashtag"].tolist() == ["#delayed"]
    assert len(app.get("plotly_chart")) == 2


def test_hashtag_search_without_a_match_shows_a_message_and_no_charts():
    app = open_page(HASHTAG_PAGE, make_tagged())
    app.text_input(key="hashtag_search").input("zzzzz").run()
    assert not app.exception
    assert any(config.NO_HASHTAG_MATCH_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_tc15_page_without_hashtags_shows_the_friendly_message():
    labeled = pd.DataFrame({TEXT: ["no tags here", "still none"], SENT: ["neutral", "neutral"]})
    app = open_page(HASHTAG_PAGE, labeled)
    assert not app.exception
    assert any(config.NO_HASHTAGS_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


# ---------------------------------------------------------------------------
# Engagement page
# ---------------------------------------------------------------------------
def test_engagement_page_without_data_shows_a_friendly_message():
    app = open_page(ENGAGEMENT_PAGE)
    assert not app.exception
    assert any("No data has been analyzed yet" in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_engagement_page_defaults_to_likes_plus_reposts():
    app = open_page(ENGAGEMENT_PAGE, make_hand())
    assert not app.exception
    assert app.selectbox(key="engagement_metric").options == ["likes", "reposts", "engagement"]
    assert app.selectbox(key="engagement_metric").value == "engagement"

    values = kpi_values(app)  # equals the hand calculation of TC16
    assert (values["Total"], values["Mean"], values["Median"], values["Highest"]) == ("20", "5.00", "4.00", "12")
    assert len(app.get("plotly_chart")) == 1

    top = app.dataframe[1].value  # dataframe[0] is the summary table
    assert top[TEXT].tolist() == ["a", "c", "d"]  # row b has 0 and is not listed
    assert top["engagement"].tolist() == [12, 6, 2]
    assert top["rank"].tolist() == [1, 2, 3]


def test_metric_selector_changes_cards_and_top_table():
    app = open_page(ENGAGEMENT_PAGE, make_hand())
    app.selectbox(key="engagement_metric").select("likes").run()
    assert not app.exception

    values = kpi_values(app)
    assert (values["Total"], values["Mean"], values["Median"], values["Highest"]) == ("16", "4.00", "3.00", "10")
    assert app.dataframe[1].value[TEXT].tolist() == ["a", "c", "d"]


def test_top_tweets_slider_limits_the_table():
    app = open_page(ENGAGEMENT_PAGE, make_hand())
    app.slider(key="engagement_top_n").set_value(2).run()
    assert not app.exception
    assert app.dataframe[1].value[TEXT].tolist() == ["a", "c"]


def test_summary_table_lists_every_metric():
    app = open_page(ENGAGEMENT_PAGE, make_hand())
    summary = app.dataframe[0].value
    assert summary["metric"].tolist() == ["likes", "reposts", "engagement"]
    assert summary["total"].tolist() == [16, 4, 20]


def test_tc17_page_without_engagement_columns_shows_an_information_message():
    labeled = make_hand().drop(columns=["likes", "reposts"])
    app = open_page(ENGAGEMENT_PAGE, labeled)
    assert not app.exception
    assert not app.error
    assert any(config.NO_ENGAGEMENT_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0
    assert len(app.dataframe) == 0


def test_page_with_only_reposts_offers_one_metric_and_a_note():
    labeled = make_hand().drop(columns=["likes"])
    app = open_page(ENGAGEMENT_PAGE, labeled)
    assert not app.exception
    assert app.selectbox(key="engagement_metric").options == ["reposts"]
    assert any("No likes column" in info.value for info in app.info)
    assert kpi_values(app)["Total"] == "4"


def test_all_zero_values_show_a_message_instead_of_a_table():
    labeled = pd.DataFrame({TEXT: ["a", "b"], "likes": [0, 0], SENT: ["neutral", "negative"]})
    app = open_page(ENGAGEMENT_PAGE, labeled)
    assert not app.exception
    assert any(config.NO_TOP_TWEETS_MESSAGE in info.value for info in app.info)
    assert any("values are 0" in info.value for info in app.info)


# ---------------------------------------------------------------------------
# Real pipeline results
# ---------------------------------------------------------------------------
needs_artifacts = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists() and config.SAMPLE_DATA_PATH.exists()),
    reason="run python -m src.train and python -m src.trends first",
)


def open_with_results(path: str, results: dict) -> AppTest:
    app = AppTest.from_file(path, default_timeout=TIMEOUT)
    app.session_state["results"] = {**results, "model_name": config.DEFAULT_MODEL}
    app.session_state["source_name"] = "real file"
    return app.run()


@needs_artifacts
def test_both_pages_work_on_the_real_sample_file():
    result = run_pipeline(config.SAMPLE_DATA_PATH)
    assert result["ok"] is True
    labeled = result["labeled"]

    hashtags_app = open_with_results(HASHTAG_PAGE, result)
    assert not hashtags_app.exception
    assert not hashtags_app.error

    engagement_app = open_with_results(ENGAGEMENT_PAGE, result)
    assert not engagement_app.exception
    assert not engagement_app.error
    expected = int(labeled["likes"].sum() + labeled["reposts"].sum())
    assert kpi_values(engagement_app)["Total"] == f"{expected:,}"
    assert len(engagement_app.get("plotly_chart")) == 1


@needs_artifacts
def test_tc17_uploaded_file_without_engagement_columns(tmp_path):
    paths = {p.name: p for p in write_edge_files(tmp_path)}
    result = run_pipeline(paths["edge_no_engagement.csv"])
    assert result["ok"] is True

    engagement_app = open_with_results(ENGAGEMENT_PAGE, result)
    assert not engagement_app.exception
    assert any(config.NO_ENGAGEMENT_MESSAGE in info.value for info in engagement_app.info)

    hashtags_app = open_with_results(HASHTAG_PAGE, result)
    assert not hashtags_app.exception
    table = hashtags_app.dataframe[0].value
    assert table["hashtag"].tolist()[0] == "#fail"  # used twice in the edge file
    assert table["count"].tolist()[0] == 2