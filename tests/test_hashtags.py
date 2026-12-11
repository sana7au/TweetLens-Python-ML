"""Tests for src/hashtags.py (TC14 and TC15 of the testing plan, plus extras)."""

import pandas as pd
import pytest

from src import config
from src.hashtags import (
    analyze_hashtags,
    count_hashtags,
    hashtag_sentiment_counts,
    search_hashtags,
    tweet_hashtags,
)

TEXT = config.TEXT_COLUMN
SENT = config.SENTIMENT_COLUMN


def counts_of(table: pd.DataFrame) -> dict:
    return dict(zip(table["hashtag"], table["count"]))


def test_tc14_hashtags_are_case_insensitive_across_tweets():
    df = pd.DataFrame({TEXT: ["Flight #A delayed", "again #a", "nice #B"]})
    table = count_hashtags(df)
    assert counts_of(table) == {"a": 2, "b": 1}
    assert table["hashtag"].tolist() == ["a", "b"]


def test_tc14_hashtags_are_case_insensitive_inside_one_tweet():
    df = pd.DataFrame({TEXT: ["Flight #A then #a and #B"]})
    table = count_hashtags(df)
    assert counts_of(table) == {"a": 2, "b": 1}
    # 'a' occurs twice but in only one tweet
    assert dict(zip(table["hashtag"], table["tweets"])) == {"a": 1, "b": 1}


def test_tc15_no_hashtags_gives_empty_result_and_friendly_message():
    df = pd.DataFrame({TEXT: ["no tags here", "still none"]})

    table = count_hashtags(df)
    assert table.empty
    assert list(table.columns) == config.HASHTAG_COUNT_COLUMNS

    result = analyze_hashtags(df)
    assert result["available"] is False
    assert result["message"] == config.NO_HASHTAGS_MESSAGE
    assert result["top"].empty
    assert result["by_sentiment"] is None
    assert result["summary"]["tweets_with_hashtag"] == 0
    assert result["summary"]["share_with_hashtag_pct"] == 0.0


def test_ranking_is_sorted_by_count_then_alphabetically():
    df = pd.DataFrame({TEXT: ["#b", "#a", "#c #c"]})
    table = count_hashtags(df)
    assert table["hashtag"].tolist() == ["c", "a", "b"]
    assert table["count"].tolist() == [2, 1, 1]


def test_top_n_limits_the_ranking():
    df = pd.DataFrame({TEXT: ["#a #a #a", "#b #b", "#c"]})
    assert count_hashtags(df, top_n=2)["hashtag"].tolist() == ["a", "b"]
    assert len(count_hashtags(df)) == 3  # no limit by default


def test_numbers_and_html_entities_are_not_hashtags():
    df = pd.DataFrame({TEXT: ["it&#39;s fine #1", "gate #12 delay", "real #tag"]})
    assert counts_of(count_hashtags(df)) == {"tag": 1}


def test_missing_text_is_treated_as_no_hashtags():
    df = pd.DataFrame({TEXT: [None, "#x"]})
    assert tweet_hashtags(df) == [[], ["x"]]
    result = analyze_hashtags(df)
    assert result["summary"]["tweets_total"] == 2
    assert result["summary"]["tweets_with_hashtag"] == 1
    assert result["summary"]["share_with_hashtag_pct"] == 50.0


def test_raw_text_is_preferred_and_hashtags_column_is_the_fallback():
    both = pd.DataFrame({TEXT: ["#real"], config.HASHTAGS_COLUMN: ["fake"]})
    assert tweet_hashtags(both) == [["real"]]

    only_column = pd.DataFrame({config.HASHTAGS_COLUMN: ["a b", None, ""]})
    assert tweet_hashtags(only_column) == [["a", "b"], [], []]

    with pytest.raises(KeyError):
        tweet_hashtags(pd.DataFrame({"comment": ["#x"]}))


def test_sentiment_split_adds_up_to_the_hashtag_counts():
    df = pd.DataFrame(
        {
            TEXT: ["#a good", "#a bad", "#b ok", "no tag"],
            SENT: ["positive", "negative", "neutral", "positive"],
        }
    )
    split = hashtag_sentiment_counts(df)
    assert list(split.columns) == ["hashtag", "negative", "neutral", "positive", "total"]

    row_a = split[split["hashtag"] == "a"].iloc[0]
    assert (row_a["negative"], row_a["neutral"], row_a["positive"], row_a["total"]) == (1, 0, 1, 2)
    row_b = split[split["hashtag"] == "b"].iloc[0]
    assert (row_b["neutral"], row_b["total"]) == (1, 1)

    # FR-16: stacked bar totals equal the hashtag counts
    ranking = count_hashtags(df)
    merged = split.merge(ranking, on="hashtag")
    assert (merged["total"] == merged["count"]).all()


def test_sentiment_split_only_covers_the_top_n():
    df = pd.DataFrame(
        {TEXT: ["#a #a #a", "#b #b", "#c"], SENT: ["negative", "neutral", "positive"]}
    )
    assert hashtag_sentiment_counts(df, top_n=2)["hashtag"].tolist() == ["a", "b"]


def test_sentiment_split_needs_the_sentiment_column():
    with pytest.raises(KeyError):
        hashtag_sentiment_counts(pd.DataFrame({TEXT: ["#a"]}))


def test_search_is_case_insensitive_and_ignores_the_hash_sign():
    table = count_hashtags(pd.DataFrame({TEXT: ["#delayed", "#delay", "#fail"]}))

    assert sorted(search_hashtags(table, "#DEL")["hashtag"]) == ["delay", "delayed"]
    assert search_hashtags(table, "FAIL")["hashtag"].tolist() == ["fail"]
    assert len(search_hashtags(table, "")) == 3
    assert len(search_hashtags(table, None)) == 3
    assert search_hashtags(table, "zzz").empty
    assert search_hashtags(table.iloc[0:0], "a").empty  # an empty ranking does not crash


def test_analyze_with_sentiment_returns_all_parts():
    df = pd.DataFrame(
        {
            TEXT: ["Late #Delayed #fail", "Great #delayed", "plain", "#fail #fail bad"],
            SENT: ["negative", "positive", "neutral", "negative"],
        }
    )
    result = analyze_hashtags(df, top_n=5)

    assert result["available"] is True
    assert result["message"] == ""
    assert result["summary"] == {
        "tweets_total": 4,
        "tweets_with_hashtag": 3,
        "share_with_hashtag_pct": 75.0,
        "total_occurrences": 5,
        "unique_hashtags": 2,
    }
    assert counts_of(result["top"]) == {"fail": 3, "delayed": 2}
    assert result["by_sentiment"] is not None
    assert result["by_sentiment"]["total"].tolist() == result["top"]["count"].tolist()


def test_analyze_without_sentiment_column_has_no_split():
    result = analyze_hashtags(pd.DataFrame({TEXT: ["#a", "#b"]}))
    assert result["available"] is True
    assert result["by_sentiment"] is None


def test_top_n_is_kept_inside_the_slider_limits():
    texts = [f"#tag{i}" for i in range(config.MAX_TOP_HASHTAGS + 10)]
    df = pd.DataFrame({TEXT: texts})

    assert len(analyze_hashtags(df, top_n=0)["top"]) == 1
    assert len(analyze_hashtags(df, top_n=10_000)["top"]) == config.MAX_TOP_HASHTAGS
    assert len(analyze_hashtags(df, top_n=10_000)["ranking"]) == config.MAX_TOP_HASHTAGS + 10


def test_input_table_is_not_modified():
    df = pd.DataFrame({TEXT: ["#a", "#b"]}, index=[5, 9])
    analyze_hashtags(df)
    count_hashtags(df)
    assert df.index.tolist() == [5, 9]
    assert list(df.columns) == [TEXT]


@pytest.mark.skipif(not config.CLEAN_DATA_PATH.exists(), reason="clean.csv has not been built yet")
def test_real_dataset_hashtag_analysis_is_consistent():
    from src.features import load_clean_data

    df = load_clean_data()
    result = analyze_hashtags(df)

    assert result["available"] is True
    ranking = result["ranking"]
    assert ranking["count"].is_monotonic_decreasing
    assert ranking["count"].sum() == result["summary"]["total_occurrences"]
    assert 0 < result["summary"]["share_with_hashtag_pct"] < 100
    assert (ranking["tweets"] <= ranking["count"]).all()
    assert ranking["hashtag"].str.islower().all() or ranking["hashtag"].str.isdigit().any()