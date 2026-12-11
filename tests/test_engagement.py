"""Tests for src/engagement.py (TC16 and TC17 of the testing plan, plus extras)."""

import pandas as pd
import pytest

from src import config
from src.engagement import (
    analyze_engagement,
    engagement_by_sentiment,
    metric_options,
    normalize_engagement,
    summarize_engagement,
    top_engaged_tweets,
)

TEXT = config.TEXT_COLUMN
SENT = config.SENTIMENT_COLUMN


def make_hand() -> pd.DataFrame:
    """4 rows with known values, so every result can be checked by hand.

    likes 10,0,5,1 | reposts 2,0,1,1 | likes + reposts 12,0,6,2
    """
    return pd.DataFrame(
        {
            "tweet_id": [1, 2, 3, 4],
            TEXT: ["a", "b", "c", "d"],
            "likes": [10, 0, 5, 1],
            "reposts": [2, 0, 1, 1],
            SENT: ["negative", "negative", "positive", "neutral"],
        }
    )


def test_tc16_totals_means_and_medians_equal_hand_calculation():
    table = summarize_engagement(make_hand()).set_index("metric")

    assert list(table.index) == ["likes", "reposts", "engagement"]
    # columns: total, mean, median, max, nonzero_tweets
    assert table.loc["likes"].tolist() == [16, 4.0, 3.0, 10, 3]
    assert table.loc["reposts"].tolist() == [4, 1.0, 1.0, 2, 3]
    assert table.loc["engagement"].tolist() == [20, 5.0, 4.0, 12, 3]


def test_average_engagement_by_sentiment_equals_hand_calculation():
    table = engagement_by_sentiment(make_hand())
    assert list(table.columns) == ["sentiment", "tweets", "mean_likes", "mean_reposts", "mean_engagement"]
    assert table["sentiment"].tolist() == config.CLASS_ORDER

    by_class = table.set_index("sentiment")
    assert by_class.loc["negative"].tolist() == [2, 5.0, 1.0, 6.0]
    assert by_class.loc["neutral"].tolist() == [1, 1.0, 1.0, 2.0]
    assert by_class.loc["positive"].tolist() == [1, 5.0, 1.0, 6.0]


def test_a_class_without_tweets_has_zero_tweets_and_zero_means():
    df = pd.DataFrame({"likes": [4, 2], SENT: ["negative", "negative"]})
    table = engagement_by_sentiment(df).set_index("sentiment")
    assert table.loc["negative", "tweets"] == 2
    assert table.loc["negative", "mean_likes"] == 3.0
    assert table.loc["positive"].tolist() == [0, 0.0]
    assert table.loc["neutral"].tolist() == [0, 0.0]


def test_by_sentiment_needs_the_sentiment_column():
    with pytest.raises(KeyError):
        engagement_by_sentiment(pd.DataFrame({"likes": [1]}))


def test_tc17_no_engagement_columns_gives_information_not_error():
    df = pd.DataFrame({TEXT: ["a", "b"], SENT: ["negative", "positive"]})

    result = analyze_engagement(df)
    assert result["available"] is False
    assert result["message"] == config.NO_ENGAGEMENT_MESSAGE
    assert result["metric_options"] == []
    assert result["default_metric"] is None
    assert result["summary"].empty
    assert result["top"].empty
    assert result["by_sentiment"] is None
    assert result["tweets_total"] == 2

    # the lower-level functions also return empty tables instead of raising
    assert metric_options(df) == []
    assert summarize_engagement(df).empty
    assert top_engaged_tweets(df).empty
    assert engagement_by_sentiment(df).empty


@pytest.mark.parametrize(("column", "missing"), [("likes", "reposts"), ("reposts", "likes")])
def test_only_one_engagement_column_still_works(column, missing):
    df = pd.DataFrame({TEXT: ["a", "b"], column: [3, 1]})
    result = analyze_engagement(df)

    assert result["available"] is True
    assert result["metric_options"] == [column]
    assert result["default_metric"] == column
    assert result["summary"]["metric"].tolist() == [column]
    assert any(missing in note for note in result["notes"])
    assert result["top"][column].tolist() == [3, 1]


def test_invalid_values_become_zero_and_engagement_is_added():
    df = pd.DataFrame({"likes": ["5", "x", -2, 1.5, None], "reposts": [1, 2, 3, 4, 5]})
    out = normalize_engagement(df)

    assert out["likes"].tolist() == [5, 0, 0, 0, 0]
    assert out["reposts"].tolist() == [1, 2, 3, 4, 5]
    assert out["engagement"].tolist() == [6, 2, 3, 4, 5]
    assert str(out["likes"].dtype) == "int64"


def test_normalize_does_not_modify_the_input_table():
    df = pd.DataFrame({"likes": ["5", "x"]}, index=[7, 8])
    out = normalize_engagement(df)

    assert df["likes"].tolist() == ["5", "x"]
    assert df.index.tolist() == [7, 8]
    assert "engagement" not in df.columns
    assert out.index.tolist() == [0, 1]


def test_top_tweets_are_sorted_ranked_and_skip_zero_engagement():
    top = top_engaged_tweets(make_hand())

    assert top["rank"].tolist() == [1, 2, 3]
    assert top[TEXT].tolist() == ["a", "c", "d"]  # row b has 0 and is not listed
    assert top["tweet_id"].tolist() == [1, 3, 4]
    assert top["engagement"].tolist() == [12, 6, 2]
    assert SENT in top.columns


def test_top_tweets_ties_keep_the_original_order_and_top_n_limits():
    df = pd.DataFrame({TEXT: ["a", "b", "c"], "likes": [3, 3, 3]})
    assert top_engaged_tweets(df, top_n=2)[TEXT].tolist() == ["a", "b"]


def test_top_tweets_can_use_a_chosen_metric():
    top = top_engaged_tweets(make_hand(), metric="reposts")
    assert top[TEXT].tolist() == ["a", "c", "d"]
    assert top["reposts"].tolist() == [2, 1, 1]


def test_unknown_metric_raises_a_friendly_value_error():
    with pytest.raises(ValueError, match="Unknown metric"):
        top_engaged_tweets(make_hand(), metric="views")
    # 'engagement' is only offered when both columns exist
    with pytest.raises(ValueError, match="Unknown metric"):
        top_engaged_tweets(pd.DataFrame({"likes": [1, 2]}), metric="engagement")


def test_top_n_is_kept_inside_the_limits():
    df = pd.DataFrame({"likes": list(range(1, config.MAX_TOP_TWEETS + 11))})
    assert len(top_engaged_tweets(df, top_n=0)) == 1
    assert len(top_engaged_tweets(df, top_n=10_000)) == config.MAX_TOP_TWEETS


def test_all_zero_values_give_a_note_and_an_empty_top_table():
    result = analyze_engagement(pd.DataFrame({TEXT: ["a", "b"], "likes": [0, 0]}))
    assert result["available"] is True
    assert any("values are 0" in note for note in result["notes"])
    assert result["top"].empty
    assert result["summary"]["total"].tolist() == [0]


def test_analyze_returns_all_parts_with_and_without_sentiment():
    result = analyze_engagement(make_hand(), top_n=2)
    assert result["available"] is True
    assert result["message"] == ""
    assert result["notes"] == []
    assert result["metric_options"] == ["likes", "reposts", "engagement"]
    assert result["default_metric"] == "engagement"
    assert result["tweets_total"] == 4
    assert result["by_sentiment"] is not None
    assert result["top"][TEXT].tolist() == ["a", "c"]

    no_sentiment = analyze_engagement(make_hand().drop(columns=[SENT]))
    assert no_sentiment["by_sentiment"] is None
    assert no_sentiment["available"] is True


def test_an_empty_table_does_not_crash():
    result = analyze_engagement(pd.DataFrame({"likes": []}))
    assert result["available"] is True
    assert result["summary"]["total"].tolist() == [0]
    assert result["summary"]["mean"].tolist() == [0.0]
    assert result["top"].empty
    assert result["notes"] == ["No reposts column was found, so only likes is summarized."]


@pytest.mark.skipif(not config.CLEAN_DATA_PATH.exists(), reason="clean.csv has not been built yet")
def test_real_dataset_reposts_are_analyzed():
    from src.features import load_clean_data
    from src.validators import map_columns

    mapped, _ = map_columns(load_clean_data())
    result = analyze_engagement(mapped)

    assert result["available"] is True
    assert result["metric_options"] == ["reposts"]  # the airline dataset has no likes column
    assert any("likes" in note for note in result["notes"])

    raw = pd.to_numeric(mapped["reposts"], errors="coerce").fillna(0)
    assert result["summary"].iloc[0]["total"] == int(raw.sum())
    assert result["top"]["reposts"].is_monotonic_decreasing
    assert result["top"]["reposts"].iloc[0] == int(raw.max())