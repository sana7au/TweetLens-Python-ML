"""Tests for src/features.py (TC09 and TC10 of the testing plan, plus extras)."""

import pandas as pd
import pytest

from src import config
from src.features import (
    build_vectorizer,
    fit_vectorizer,
    load_clean_data,
    load_split,
    load_vectorizer,
    make_split,
    proportion_gap,
    save_split,
    save_vectorizer,
)

LABEL = config.LABEL_COLUMN
TEXT = config.CLEAN_TEXT_COLUMN

# With min_df=2 only "good", "bad" and "service" survive in this tiny corpus
TRAIN_TEXTS = ["good flight", "good service", "bad delay", "bad service", "good trip"]


def make_df(n_neg: int = 120, n_neu: int = 50, n_pos: int = 30) -> pd.DataFrame:
    labels = ["negative"] * n_neg + ["neutral"] * n_neu + ["positive"] * n_pos
    return pd.DataFrame(
        {
            "tweet_id": range(len(labels)),
            LABEL: labels,
            TEXT: [f"tweet number {i} about flight" for i in range(len(labels))],
        }
    )


def test_split_is_80_20_and_has_no_overlap():
    df = make_df()
    train, test = make_split(df)
    assert len(train) == 160
    assert len(test) == 40
    assert set(train["tweet_id"]).isdisjoint(set(test["tweet_id"]))
    assert set(train["tweet_id"]) | set(test["tweet_id"]) == set(df["tweet_id"])


def test_tc10_class_proportions_match_within_one_point():
    df = make_df()
    train, test = make_split(df)
    table, gap = proportion_gap(df, train, test)
    assert list(table.columns) == ["full", "train", "test"]
    assert gap <= config.SPLIT_TOLERANCE_PP
    assert table["train"].sum() == pytest.approx(100, abs=0.05)
    assert table["test"].sum() == pytest.approx(100, abs=0.05)


def test_split_is_reproducible_with_same_seed():
    df = make_df()
    first_train, first_test = make_split(df)
    second_train, second_test = make_split(df)
    assert first_train.equals(second_train)
    assert first_test.equals(second_test)


def test_different_seed_gives_a_different_split():
    df = make_df()
    default_train, _ = make_split(df)
    other_train, _ = make_split(df, seed=1)
    assert default_train["tweet_id"].tolist() != other_train["tweet_id"].tolist()


def test_tc09_vocabulary_comes_from_training_data_only():
    vec = fit_vectorizer(TRAIN_TEXTS)
    assert set(vec.vocabulary_) == {"good", "bad", "service"}

    # "zebra" appears twice, but only in the test texts
    test_texts = ["zebra good", "zebra bad"]
    matrix = vec.transform(test_texts)

    assert "zebra" not in vec.vocabulary_  # test-only words are ignored
    assert matrix.shape == (2, len(vec.vocabulary_))  # rows x vocabulary

    # Proof that fitting on train + test WOULD leak the test words into the vocabulary
    leaky = fit_vectorizer(TRAIN_TEXTS + test_texts)
    assert "zebra" in leaky.vocabulary_


def test_tokenizer_keeps_negations_apostrophes_and_emphasis():
    analyzer = build_vectorizer().build_analyzer()
    tokens = analyzer("i don't like it, not good!")
    assert "don't" in tokens
    assert "don" not in tokens
    assert "not" in tokens
    assert "not good" in tokens  # bigram
    assert "!" in tokens


def test_vectorizer_settings_match_the_plan():
    vec = build_vectorizer()
    assert vec.ngram_range == (1, 2)
    assert vec.max_features == 10000
    assert vec.min_df == 2
    assert vec.sublinear_tf is True


def test_vectorizer_save_and_load_roundtrip(tmp_path):
    vec = fit_vectorizer(TRAIN_TEXTS)
    path = save_vectorizer(vec, tmp_path / "models" / "vectorizer.joblib")
    assert path.exists()

    loaded = load_vectorizer(path)
    assert loaded.vocabulary_ == vec.vocabulary_
    assert (vec.transform(["good service"]) != loaded.transform(["good service"])).nnz == 0


def test_missing_vectorizer_file_gives_friendly_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.features"):
        load_vectorizer(tmp_path / "missing.joblib")


def test_split_save_and_load_roundtrip(tmp_path):
    df = make_df()
    df.loc[0, TEXT] = "null"  # must stay text, not become NaN
    train, test = make_split(df)

    train_path, test_path = tmp_path / "train.csv", tmp_path / "test.csv"
    save_split(train, test, train_path, test_path)
    loaded_train, loaded_test = load_split(train_path, test_path)

    assert loaded_train[TEXT].tolist() == train[TEXT].tolist()
    assert loaded_test[TEXT].tolist() == test[TEXT].tolist()
    assert "null" in loaded_train[TEXT].tolist() + loaded_test[TEXT].tolist()


def test_make_split_requires_the_label_column():
    with pytest.raises(KeyError):
        make_split(pd.DataFrame({TEXT: ["a", "b"]}))


@pytest.mark.skipif(not config.CLEAN_DATA_PATH.exists(), reason="clean.csv has not been built yet")
def test_real_dataset_split_is_stratified():
    df = load_clean_data()
    train, test = make_split(df)
    _, gap = proportion_gap(df, train, test)
    assert gap <= config.SPLIT_TOLERANCE_PP
    assert len(train) + len(test) == len(df)
    assert abs(len(test) / len(df) - config.TEST_SIZE) < 0.01