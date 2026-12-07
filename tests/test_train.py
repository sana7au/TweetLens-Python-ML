"""Tests for src/train.py (TC11 of the testing plan, plus extras)."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import fit_vectorizer, load_split, load_vectorizer, transform_texts
from src.train import (
    build_logreg,
    cross_validate_c,
    load_model,
    save_model,
    train_logreg_model,
)

NEG = ["terrible late delay", "worst delay cancelled", "lost bag terrible"]
NEU = ["flight tomorrow gate", "what time boarding", "need seat change"]
POS = ["great amazing thanks", "thank you wonderful", "love this flight great"]


def make_corpus(per_class: int = 24) -> tuple[list[str], list[str]]:
    """Small separable corpus. The number token n0..n4 repeats, so min_df=2 keeps words."""
    texts, labels = [], []
    for label, templates in (("negative", NEG), ("neutral", NEU), ("positive", POS)):
        for i in range(per_class):
            texts.append(f"{templates[i % 3]} n{i % 5}")
            labels.append(label)
    return texts, labels


def test_build_logreg_uses_balanced_class_weights_and_seed():
    model = build_logreg(2.0)
    assert model.C == 2.0
    assert model.class_weight == "balanced"
    assert model.random_state == config.RANDOM_SEED


def test_tc11_probabilities_sum_to_one_on_a_small_model():
    texts, labels = make_corpus()
    vec = fit_vectorizer(texts)
    x = transform_texts(vec, texts)
    model = train_logreg_model(x, labels, 1.0)

    probs = model.predict_proba(x[:100])
    assert probs.shape[1] == 3
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert ((probs >= 0) & (probs <= 1)).all()
    assert list(model.classes_) == config.CLASS_ORDER


def test_model_learns_an_easy_problem():
    texts, labels = make_corpus()
    vec = fit_vectorizer(texts)
    model = train_logreg_model(transform_texts(vec, texts), labels, 5.0)
    predicted = model.predict(transform_texts(vec, ["great amazing thanks", "terrible late delay"]))
    assert list(predicted) == ["positive", "negative"]


def test_cross_validation_returns_a_grid_value_and_a_full_table():
    texts, labels = make_corpus()
    grid = [0.5, 1, 2]
    best_c, table = cross_validate_c(texts, labels, c_grid=grid, folds=3)

    assert best_c in grid
    assert isinstance(table, pd.DataFrame)
    assert table["C"].tolist() == [0.5, 1.0, 2.0]
    assert list(table.columns) == ["C", "cv_macro_f1_mean", "cv_macro_f1_std"]
    assert table["cv_macro_f1_mean"].between(0, 1).all()
    # The best C must be the one with the highest mean macro-F1
    assert table.loc[table["C"] == best_c, "cv_macro_f1_mean"].iloc[0] == table["cv_macro_f1_mean"].max()


def test_cross_validation_is_reproducible():
    texts, labels = make_corpus()
    first = cross_validate_c(texts, labels, c_grid=[0.5, 1], folds=3)
    second = cross_validate_c(texts, labels, c_grid=[0.5, 1], folds=3)
    assert first[0] == second[0]
    assert first[1].equals(second[1])


def test_model_save_and_load_roundtrip(tmp_path):
    texts, labels = make_corpus()
    vec = fit_vectorizer(texts)
    x = transform_texts(vec, texts)
    model = train_logreg_model(x, labels, 1.0)

    path = save_model(model, tmp_path / "models" / "logreg.joblib")
    assert path.exists()

    loaded = load_model(path)
    assert np.allclose(model.predict_proba(x), loaded.predict_proba(x))
    assert list(loaded.classes_) == list(model.classes_)


def test_missing_model_file_gives_friendly_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        load_model(tmp_path / "missing.joblib")


@pytest.mark.skipif(
    not (config.LOGREG_PATH.exists() and config.VECTORIZER_PATH.exists() and config.TRAIN_DATA_PATH.exists()),
    reason="run python -m src.features and python -m src.train first",
)
def test_tc11_saved_model_probabilities_sum_to_one_on_100_real_rows():
    train_df, _ = load_split()
    vec = load_vectorizer()
    model = load_model()

    x = transform_texts(vec, train_df[config.CLEAN_TEXT_COLUMN].head(100))
    probs = model.predict_proba(x)

    assert probs.shape == (100, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert list(model.classes_) == config.CLASS_ORDER
    assert model.n_features_in_ == len(vec.vocabulary_)  # model and vectorizer belong together