"""Tests for the comparison models (module M08): src/train.py and src/evaluate.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from src import config
from src.evaluate import compare_models, load_metrics, plot_model_comparison
from src.features import fit_vectorizer, load_vectorizer, transform_texts
from src.train import (
    build_ann,
    build_decision_tree,
    build_knn,
    build_logreg,
    load_model,
    tune_with_cv,
)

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
def trained():
    """Train all four models once on the small corpus."""
    texts, labels = make_corpus()
    vec = fit_vectorizer(texts)
    x = transform_texts(vec, texts)
    models = {
        "Logistic Regression": build_logreg(1.0),
        "KNN": build_knn(5),
        "Decision Tree": build_decision_tree(5),
        "ANN": build_ann().set_params(early_stopping=False, max_iter=300),
    }
    for model in models.values():
        model.fit(x, labels)
    return {"models": models, "x": x, "labels": labels}


def test_builders_follow_the_plan():
    knn = build_knn(11)
    assert knn.n_neighbors == 11
    assert knn.metric == "cosine"
    assert knn.algorithm == "brute"

    tree = build_decision_tree(20)
    assert tree.max_depth == 20
    assert tree.class_weight == "balanced"
    assert tree.random_state == config.RANDOM_SEED

    ann = build_ann()
    assert ann.hidden_layer_sizes == (128,)
    assert ann.activation == "relu"
    assert ann.early_stopping is True
    assert ann.random_state == config.RANDOM_SEED


def test_tune_knn_returns_a_grid_value_and_a_full_table():
    texts, labels = make_corpus()
    grid = [3, 5, 9]
    best, table = tune_with_cv(build_knn(grid[0]), "n_neighbors", grid, texts, labels, folds=3)

    assert best in grid
    assert table["value"].tolist() == grid
    assert list(table.columns) == ["parameter", "value", "cv_macro_f1_mean", "cv_macro_f1_std"]
    assert table["cv_macro_f1_mean"].between(0, 1).all()
    assert table.loc[table["value"] == best, "cv_macro_f1_mean"].iloc[0] == table["cv_macro_f1_mean"].max()


def test_tune_decision_tree_returns_a_grid_value():
    texts, labels = make_corpus()
    grid = [2, 5]
    best, table = tune_with_cv(build_decision_tree(grid[0]), "max_depth", grid, texts, labels, folds=3)

    assert best in grid
    assert (table["parameter"] == "max_depth").all()
    assert len(table) == 2


@pytest.mark.parametrize("name", ["KNN", "Decision Tree", "ANN"])
def test_tc11_comparison_models_give_probabilities_that_sum_to_one(trained, name):
    model = trained["models"][name]
    probs = model.predict_proba(trained["x"][:100])
    assert probs.shape[1] == 3
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert list(model.classes_) == config.CLASS_ORDER


def test_compare_models_gives_four_rows_with_the_expected_columns(trained):
    info = {"KNN": {"train_seconds": 0.5, "setting": "k=5"}}
    table, all_metrics = compare_models(trained["models"], trained["x"], trained["labels"], info)

    assert table["model"].tolist() == ["Logistic Regression", "KNN", "Decision Tree", "ANN"]
    for column in ["accuracy", "macro_f1", "train_seconds", "predict_seconds", "setting", "macro_f1_vs_logreg_pp"]:
        assert column in table.columns
    assert table["accuracy"].between(0, 1).all()
    assert set(all_metrics) == set(table["model"])

    lr = table[table["model"] == "Logistic Regression"].iloc[0]
    assert lr["macro_f1_vs_logreg_pp"] == 0
    knn = table[table["model"] == "KNN"].iloc[0]
    assert knn["train_seconds"] == 0.5
    assert knn["setting"] == "k=5"
    # a model without training info gets NaN instead of an error
    assert np.isnan(table.loc[table["model"] == "ANN", "train_seconds"].iloc[0])


def test_compare_models_matches_sklearn_recomputation(trained):
    table, _ = compare_models(trained["models"], trained["x"], trained["labels"])
    for name, model in trained["models"].items():
        y_pred = model.predict(trained["x"])
        row = table[table["model"] == name].iloc[0]
        assert row["accuracy"] == pytest.approx(accuracy_score(trained["labels"], y_pred), abs=1e-5)
        assert row["macro_f1"] == pytest.approx(f1_score(trained["labels"], y_pred, average="macro"), abs=1e-5)


def test_compare_models_without_models_raises_value_error(trained):
    with pytest.raises(ValueError):
        compare_models({}, trained["x"], trained["labels"])


def test_comparison_chart_is_saved(trained, tmp_path):
    table, _ = compare_models(trained["models"], trained["x"], trained["labels"])
    path = plot_model_comparison(table, tmp_path / "plots" / "comparison.png")
    assert path.exists()
    assert path.stat().st_size > 0


ALL_MODEL_FILES = list(config.MODEL_FILES.values())


@pytest.mark.skipif(
    not (
        all(path.exists() for path in ALL_MODEL_FILES)
        and config.MODEL_COMPARISON_PATH.exists()
        and config.VECTORIZER_PATH.exists()
    ),
    reason="run python -m src.train first",
)
def test_saved_comparison_has_four_rows_and_all_models_load():
    table = pd.read_csv(config.MODEL_COMPARISON_PATH)
    assert table["model"].tolist() == list(config.MODEL_FILES)
    assert table[["accuracy", "macro_f1", "train_seconds"]].notna().all().all()

    vocabulary_size = len(load_vectorizer().vocabulary_)
    for name, path in config.MODEL_FILES.items():
        model = load_model(path)
        assert model.n_features_in_ == vocabulary_size
        assert list(model.classes_) == config.CLASS_ORDER


@pytest.mark.skipif(
    not (config.MODEL_COMPARISON_PATH.exists() and config.METRICS_PATH.exists()),
    reason="run python -m src.train first",
)
def test_logreg_row_matches_metrics_json():
    table = pd.read_csv(config.MODEL_COMPARISON_PATH)
    row = table[table["model"] == "Logistic Regression"].iloc[0]
    assert row["accuracy"] == pytest.approx(load_metrics()["accuracy"], abs=1e-5)