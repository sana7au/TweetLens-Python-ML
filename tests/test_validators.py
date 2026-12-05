"""Tests for src/validators.py (TC05 to TC08 of the testing plan, plus extras)."""

import io

import pandas as pd
import pytest

from src import config
from src.validators import ValidationError, load_and_validate


def csv_bytes(text: str, encoding: str = "utf-8") -> bytes:
    return text.encode(encoding)


def test_tc05_missing_text_column_gives_friendly_error():
    with pytest.raises(ValidationError) as exc:
        load_and_validate(csv_bytes("id,comment\n1,hello\n"))
    message = str(exc.value)
    assert "No text column found" in message
    for name in ["text", "tweet", "content", "full_text"]:
        assert name in message
    assert "comment" in message  # lists the columns that were found


def test_tc06_header_aliases_are_mapped():
    df, report = load_and_validate(csv_bytes("tweet,retweets\nhello world,3\n"))
    assert "text" in df.columns
    assert "reposts" in df.columns
    assert df["reposts"].iloc[0] == 3
    assert report["mapped_columns"] == {"text": "tweet", "reposts": "retweets"}


def test_tc07_empty_file():
    with pytest.raises(ValidationError) as exc:
        load_and_validate(b"")
    assert "empty" in str(exc.value).lower()


def test_tc07_headers_only_file_has_no_rows():
    with pytest.raises(ValidationError) as exc:
        load_and_validate(csv_bytes("text\n"))
    assert "no rows" in str(exc.value).lower()


def test_tc08_latin1_file_loads_without_crash():
    df, report = load_and_validate(csv_bytes("text\ncafé is nice\n", encoding="latin-1"))
    assert report["encoding"] == "latin-1"
    assert df["text"].iloc[0] == "café is nice"


def test_utf8_file_with_bom_loads():
    df, report = load_and_validate(csv_bytes("\ufefftext\nhello\n"))
    assert report["encoding"] == "utf-8"
    assert "text" in df.columns


def test_header_names_are_trimmed_and_case_insensitive():
    df, _ = load_and_validate(csv_bytes("Tweet , Favorites\nhi,2\n"))
    assert df["text"].iloc[0] == "hi"
    assert df["likes"].iloc[0] == 2


def test_oversized_file_is_rejected():
    too_big = b"a" * (config.MAX_UPLOAD_BYTES + 1)
    with pytest.raises(ValidationError) as exc:
        load_and_validate(too_big)
    assert f"{config.MAX_UPLOAD_MB} MB" in str(exc.value)


def test_all_blank_text_is_rejected():
    with pytest.raises(ValidationError) as exc:
        load_and_validate(csv_bytes("text,likes\n,1\n,2\n"))
    assert "no usable tweets" in str(exc.value)


def test_invalid_engagement_values_become_zero_and_are_counted():
    df, report = load_and_validate(csv_bytes("text,likes,reposts\na,5,x\nb,abc,2\nc,-1,1.5\n"))
    assert df["likes"].tolist() == [5, 0, 0]
    assert df["reposts"].tolist() == [0, 2, 0]
    assert report["invalid_likes"] == 2
    assert report["invalid_reposts"] == 2


def test_missing_engagement_columns_give_info_not_error():
    df, report = load_and_validate(csv_bytes("text\nhello\n"))
    assert "likes" not in df.columns
    assert "reposts" not in df.columns
    assert report["has_likes"] is False
    assert report["has_reposts"] is False
    assert any("likes" in m.lower() for m in report["messages"])


def test_invalid_dates_are_kept_and_counted():
    raw = "text,created_at\na,2015-02-24 11:35:52 -0800\nb,not a date\n"
    df, report = load_and_validate(csv_bytes(raw))
    assert len(df) == 2  # rows are kept
    assert report["valid_dates"] == 1
    assert report["invalid_dates"] == 1
    assert df["created_at"].isna().sum() == 1


def test_airline_style_headers_are_mapped():
    raw = (
        "tweet_id,airline_sentiment,text,retweet_count,tweet_created\n"
        "1,positive,great flight,0,2015-02-24 11:35:52 -0800\n"
    )
    df, report = load_and_validate(csv_bytes(raw))
    assert {"text", "reposts", "created_at", "tweet_id", "airline_sentiment"} <= set(df.columns)
    assert report["mapped_columns"]["reposts"] == "retweet_count"
    assert report["mapped_columns"]["created_at"] == "tweet_created"


def test_file_like_and_path_inputs_work(tmp_path):
    data = csv_bytes("text\nhello world\n")
    df1, _ = load_and_validate(io.BytesIO(data))  # same interface as a Streamlit upload
    path = tmp_path / "tweets.csv"
    path.write_bytes(data)
    df2, _ = load_and_validate(path)
    assert isinstance(df1, pd.DataFrame)
    assert df1["text"].tolist() == df2["text"].tolist() == ["hello world"]


def test_missing_file_path_gives_friendly_error(tmp_path):
    with pytest.raises(ValidationError):
        load_and_validate(tmp_path / "does_not_exist.csv")