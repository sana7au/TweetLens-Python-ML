"""Tests for src/predict.py (TC11, TC12 and TC21 of the testing plan, plus extras)."""

import time

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import fit_vectorizer, load_split, transform_texts
from src.predict import (
    available_models,
    clear_cache,
    get_model,
    get_vectorizer,
    predict_dataframe,
    predict_text,
)
from src.train import build_logreg

SENT = config.SENTIMENT_COLUMN
CONF = config.CONFIDENCE_COLUMN
CLEAN = config.CLEAN_TEXT_COLUMN

NEG = ["terrible late delay", "worst delay cancelled", "lost bag terrible"]
NEU = ["flight tomorrow gate", "what time boarding", "need seat change"]
POS = ["great amazing thanks", "thank you wonderful", "love this flight great"]


def make_corpus(per_class: int = 24) -> tuple[list[str], list[str]]:
    """Small separable corpus. The tokens n0..n4 repeat, so min_df=2 keeps the words."""
    texts, labels = [], []
    for label, templates in (("negative", NEG), ("neutral", NEU), ("positive", POS)):
        for i in range(per_class):
            texts.append(f"{templates[i % 3]} n{i % 5}")
            labels.append(label)
    return texts, labels


@pytest.fixture(scope="module")
def small():
    """A tiny trained Logistic Regression with its vectorizer."""
    texts, labels = make_corpus()
    vec = fit_vectorizer(texts)
    model = build_logreg(5.0)
    model.fit(transform_texts(vec, texts), labels)
    return {"vec": vec, "model": model}


# ---------------------------------------------------------------------------
# Batch prediction (small model, no saved files needed)
# ---------------------------------------------------------------------------
def test_predict_dataframe_adds_columns_and_keeps_rows(small):
    df = pd.DataFrame(
        {CLEAN: ["great amazing thanks", "terrible late delay", "flight tomorrow gate"], "likes": [5, 0, 2]},
        index=[10, 20, 30],
    )
    out = predict_dataframe(df, model=small["model"], vectorizer=small["vec"])

    assert len(out) == 3
    assert out.index.tolist() == [0, 1, 2]
    assert out["likes"].tolist() == [5, 0, 2]  # original columns are kept
    for column in [SENT, CONF, *config.PROBABILITY_COLUMNS]:
        assert column in out.columns
    assert out[SENT].tolist() == ["positive", "negative", "neutral"]

    probs = out[config.PROBABILITY_COLUMNS].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0)  # TC11
    assert np.allclose(out[CONF], probs.max(axis=1))
    assert [config.CLASS_ORDER[i] for i in probs.argmax(axis=1)] == out[SENT].tolist()

    x = transform_texts(small["vec"], df[CLEAN])
    assert out[SENT].tolist() == small["model"].predict(x).tolist()

    assert SENT not in df.columns  # the input table is not modified
    assert df.index.tolist() == [10, 20, 30]


def test_predict_dataframe_builds_clean_text_from_raw_text(small):
    df = pd.DataFrame({config.TEXT_COLUMN: ["GREAT amazing thanks!! https://t.co/x @united"]})
    out = predict_dataframe(df, model=small["model"], vectorizer=small["vec"])

    assert out[CLEAN].iloc[0] == "great amazing thanks!!"
    assert out[SENT].iloc[0] == "positive"
    assert CLEAN not in df.columns  # the input table is not modified


def test_predicting_again_replaces_the_columns(small):
    df = pd.DataFrame({CLEAN: ["great amazing thanks", "terrible late delay"]})
    first = predict_dataframe(df, model=small["model"], vectorizer=small["vec"])
    second = predict_dataframe(first, model=small["model"], vectorizer=small["vec"])

    assert list(second.columns) == list(first.columns)
    assert second[SENT].tolist() == first[SENT].tolist()


def test_missing_text_columns_raise_key_error(small):
    with pytest.raises(KeyError):
        predict_dataframe(pd.DataFrame({"comment": ["hello"]}), model=small["model"], vectorizer=small["vec"])


def test_rows_with_empty_text_are_refused(small):
    df = pd.DataFrame({CLEAN: ["great amazing thanks", "", "   "]})
    with pytest.raises(ValueError, match="empty text"):
        predict_dataframe(df, model=small["model"], vectorizer=small["vec"])


def test_empty_table_returns_empty_prediction_columns(small):
    out = predict_dataframe(pd.DataFrame({CLEAN: []}), model=small["model"], vectorizer=small["vec"])
    assert len(out) == 0
    for column in [SENT, CONF, *config.PROBABILITY_COLUMNS]:
        assert column in out.columns


def test_model_with_wrong_classes_is_rejected(small):
    texts, labels = make_corpus()
    keep = [i for i, label in enumerate(labels) if label != "neutral"]
    x = transform_texts(small["vec"], [texts[i] for i in keep])
    two_class = build_logreg(1.0).fit(x, [labels[i] for i in keep])

    with pytest.raises(ValueError, match="classes"):
        predict_dataframe(pd.DataFrame({CLEAN: ["great"]}), model=two_class, vectorizer=small["vec"])


def test_model_and_vectorizer_that_do_not_match_are_rejected(small):
    other_vec = fit_vectorizer(["a b", "a b", "c d", "c d"])
    with pytest.raises(ValueError, match="do not match"):
        predict_dataframe(pd.DataFrame({CLEAN: ["great"]}), model=small["model"], vectorizer=other_vec)


# ---------------------------------------------------------------------------
# Single-text prediction (TC21 behaviour)
# ---------------------------------------------------------------------------
def test_predict_text_returns_label_confidence_and_probabilities(small):
    result = predict_text("terrible late delay", model=small["model"], vectorizer=small["vec"])

    assert set(result) == {"text", "clean_text", "model", "sentiment", "confidence", "probabilities"}
    assert result["sentiment"] == "negative"
    assert list(result["probabilities"]) == config.CLASS_ORDER
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["confidence"] == pytest.approx(max(result["probabilities"].values()))
    assert result["probabilities"]["negative"] == pytest.approx(result["confidence"])


def test_predict_text_matches_batch_prediction(small):
    text = "great amazing thanks"
    single = predict_text(text, model=small["model"], vectorizer=small["vec"])
    batch = predict_dataframe(pd.DataFrame({CLEAN: [text]}), model=small["model"], vectorizer=small["vec"])

    expected = batch[config.PROBABILITY_COLUMNS].iloc[0].to_numpy(dtype=float)
    assert np.allclose(list(single["probabilities"].values()), expected)
    assert single["sentiment"] == batch[SENT].iloc[0]


@pytest.mark.parametrize(
    ("bad_text", "expected"),
    [
        ("", "type a tweet"),
        ("   ", "type a tweet"),
        (None, "type a tweet"),
        ("a" * (config.MAX_SINGLE_TEXT_CHARS + 1), "too long"),
        ("https://t.co/abc @united", "no words"),
    ],
)
def test_predict_text_gives_friendly_errors(small, bad_text, expected):
    with pytest.raises(ValueError, match=expected):
        predict_text(bad_text, model=small["model"], vectorizer=small["vec"])


def test_tc21_a_300_character_text_returns_a_prediction(small):
    text = ("great flight " * 25)[:300]
    assert len(text) == 300
    result = predict_text(text, model=small["model"], vectorizer=small["vec"])
    assert result["sentiment"] in config.CLASS_ORDER


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
def test_unknown_model_name_gives_a_friendly_error():
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("SVM")


def test_missing_model_file_gives_a_friendly_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_FILES", {"Ghost": tmp_path / "ghost.joblib"})
    clear_cache()
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        get_model("Ghost")
    clear_cache()


def test_available_models_lists_only_existing_files(tmp_path, monkeypatch):
    present = tmp_path / "present.joblib"
    present.write_bytes(b"x")
    monkeypatch.setattr(
        config, "MODEL_FILES", {"Present": present, "Absent": tmp_path / "absent.joblib"}
    )
    assert available_models() == ["Present"]


# ---------------------------------------------------------------------------
# Tests with the real saved files (skipped until python -m src.train has been run)
# ---------------------------------------------------------------------------
needs_artifacts = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists() and config.TEST_DATA_PATH.exists()),
    reason="run python -m src.train first",
)


@needs_artifacts
def test_tc12_obvious_sentences_get_sensible_labels():
    assert predict_text("thank you so much great flight")["sentiment"] == "positive"
    assert predict_text("worst airline ever my bag is lost and flight delayed")["sentiment"] == "negative"
    neutral = predict_text("what time does the flight leave tomorrow")
    assert neutral["sentiment"] in config.CLASS_ORDER  # neutral is the hardest class, any valid label is accepted


@needs_artifacts
def test_tc11_real_rows_have_probabilities_that_sum_to_one():
    _, test_df = load_split()
    out = predict_dataframe(test_df[[config.TEXT_COLUMN]].head(100))

    assert len(out) == 100
    assert np.allclose(out[config.PROBABILITY_COLUMNS].sum(axis=1), 1.0)
    assert out[CONF].between(0, 1 + 1e-9).all()
    assert set(out[SENT]) <= set(config.CLASS_ORDER)


@needs_artifacts
def test_every_available_model_predicts():
    _, test_df = load_split()
    batch = test_df[[config.TEXT_COLUMN]].head(50)

    names = available_models()
    assert config.DEFAULT_MODEL in names
    for name in names:
        out = predict_dataframe(batch, name)
        assert len(out) == 50
        assert set(out[SENT]) <= set(config.CLASS_ORDER)
        assert np.allclose(out[config.PROBABILITY_COLUMNS].sum(axis=1), 1.0)


@needs_artifacts
def test_1000_rows_are_predicted_quickly():
    _, test_df = load_split()
    batch = test_df[[config.TEXT_COLUMN]].head(config.SPEED_TEST_ROWS)
    get_model()
    get_vectorizer()

    started = time.perf_counter()
    out = predict_dataframe(batch)
    seconds = time.perf_counter() - started

    assert len(out) == len(batch)
    assert seconds < 10  # the plan expects about 3 seconds; the limit here is generous for slow laptops


@needs_artifacts
def test_models_are_loaded_once_and_cached():
    clear_cache()
    first = get_model()
    assert get_model() is first
    assert get_vectorizer() is get_vectorizer()

    clear_cache()
    assert get_model() is not first