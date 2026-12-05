"""Tests for src/preprocess.py (TC01 to TC04 of the testing plan)."""

import pandas as pd
import pytest

from src.preprocess import (
    clean_text,
    extract_hashtags,
    has_negation,
    preprocess_dataframe,
)


def test_tc01_removes_url_mention_and_lowercases():
    out = clean_text("Check this https://t.co/abc @United #Delayed!!")
    assert out == "check this delayed!!"
    assert "http" not in out
    assert "@" not in out


def test_tc02_negation_words_are_kept():
    assert "not" in clean_text("not happy with the service").split()
    assert clean_text("I can't believe it's not working") == "i can't believe it's not working"


def test_html_entities_are_decoded():
    out = clean_text("Fish &amp; chips")
    assert "amp" not in out
    assert out == "fish chips"


def test_hashtags_are_case_insensitive_and_ignore_numbers():
    assert extract_hashtags("Flight #A then #a and #B") == ["a", "a", "b"]
    assert extract_hashtags("it&#39;s fine #1") == []


def test_missing_values_give_empty_results():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert extract_hashtags(None) == []


def test_has_negation():
    assert has_negation("i can't go")
    assert has_negation("never again")
    assert not has_negation("great flight")


def test_tc03_duplicates_are_removed_and_counted():
    df = pd.DataFrame({"text": ["good flight", "good flight", "bad delay"]})
    out, summary = preprocess_dataframe(df)
    assert summary["removed_duplicates"] == 1
    assert summary["rows_out"] == 2
    assert len(out) == 2


def test_tc04_blank_and_missing_rows_are_dropped_and_counted():
    df = pd.DataFrame({"text": ["good flight", "good flight", "", None, "   ", "http://x.co @a"]})
    out, summary = preprocess_dataframe(df)
    assert summary["rows_in"] == 6
    assert summary["removed_missing"] == 3
    assert summary["removed_duplicates"] == 1
    assert summary["removed_empty_after_cleaning"] == 1
    assert summary["rows_out"] == 1
    assert out["clean_text"].tolist() == ["good flight"]


def test_summary_numbers_add_up():
    df = pd.DataFrame({"text": ["a b", "a b", "", None, "@x", "nice trip"]})
    _, s = preprocess_dataframe(df)
    removed = s["removed_missing"] + s["removed_duplicates"] + s["removed_empty_after_cleaning"]
    assert s["rows_in"] - removed == s["rows_out"]


def test_hashtags_are_stored_before_cleaning():
    df = pd.DataFrame({"text": ["Late again #Delayed #BadService"]})
    out, _ = preprocess_dataframe(df)
    assert out["hashtags"].iloc[0] == "delayed badservice"
    assert out["clean_text"].iloc[0] == "late again delayed badservice"


def test_missing_text_column_raises_key_error():
    with pytest.raises(KeyError):
        preprocess_dataframe(pd.DataFrame({"comment": ["hello"]}))