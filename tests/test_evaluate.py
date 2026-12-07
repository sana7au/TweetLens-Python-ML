"""Tests for src/evaluate.py (TC13 of the testing plan, plus extras)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import config
from src.evaluate import (
    compute_metrics,
    confusion_pairs,
    find_misclassified,
    load_metrics,
    meets_targets,
    plot_confusion_matrix,
    save_metrics,
)
from src.features import load_split, load_vectorizer, transform_texts
from src.train import load_model

LABELS = config.CLASS_ORDER  # negative, neutral, positive

Y_TRUE = ["negative", "negative", "neutral", "positive"]
Y_PRED = ["negative", "neutral", "neutral", "positive"]


def test_compute_metrics_matches_hand_calculation():
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS)

    assert m["test_rows"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]

    neg, neu, pos = (m["per_class"][c] for c in LABELS)
    assert neg["precision"] == pytest.approx(1.0)
    assert neg["recall"] == pytest.approx(0.5)
    assert neg["f1"] == pytest.approx(2 / 3, abs=1e-5)
    assert neu["precision"] == pytest.approx(0.5)
    assert neu["recall"] == pytest.approx(1.0)
    assert pos["f1"] == pytest.approx(1.0)
    assert neg["support"] == 2
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3, abs=1e-5)


def test_confusion_matrix_total_equals_test_size():
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS)
    assert sum(sum(row) for row in m["confusion_matrix"]) == m["test_rows"]


def test_class_that_is_never_predicted_gives_zero_not_an_error():
    m = compute_metrics(["negative", "positive"], ["negative", "negative"], LABELS)
    assert m["per_class"]["positive"]["precision"] == 0.0
    assert m["per_class"]["positive"]["recall"] == 0.0
    assert m["per_class"]["positive"]["f1"] == 0.0


def test_length_mismatch_and_empty_input_raise_value_error():
    with pytest.raises(ValueError):
        compute_metrics(["negative"], ["negative", "neutral"], LABELS)
    with pytest.raises(ValueError):
        compute_metrics([], [], LABELS)


def test_meets_targets_checks_both_numbers():
    ok = meets_targets({"accuracy": 0.80, "macro_f1": 0.70})
    assert ok == {"accuracy_ok": True, "macro_f1_ok": True, "all_met": True}

    partly = meets_targets({"accuracy": 0.80, "macro_f1": 0.60})
    assert partly["accuracy_ok"] is True
    assert partly["macro_f1_ok"] is False
    assert partly["all_met"] is False


def test_find_misclassified_returns_only_wrong_rows():
    test_df = pd.DataFrame(
        {
            "tweet_id": [1, 2, 3],
            config.LABEL_COLUMN: ["negative", "neutral", "positive"],
            config.TEXT_COLUMN: ["a", "b", "c"],
            config.CLEAN_TEXT_COLUMN: ["a", "b", "c"],
        }
    )
    errors = find_misclassified(test_df, ["negative", "negative", "positive"], np.array([0.9, 0.6, 0.8]))

    assert len(errors) == 1
    row = errors.iloc[0]
    assert row["tweet_id"] == 2
    assert row["true_label"] == "neutral"
    assert row["predicted"] == "negative"
    assert row["confidence"] == pytest.approx(0.6)


def test_confusion_pairs_are_sorted_and_skip_the_diagonal():
    cm = [[10, 5, 1], [7, 20, 0], [2, 3, 30]]
    pairs = confusion_pairs(cm, LABELS)

    assert pairs[0] == {"true": "neutral", "predicted": "negative", "count": 7}
    assert pairs[1] == {"true": "negative", "predicted": "neutral", "count": 5}
    assert all(p["true"] != p["predicted"] for p in pairs)
    assert all(p["count"] > 0 for p in pairs)  # the zero cell is not listed


def test_confusion_matrix_image_is_saved(tmp_path):
    path = plot_confusion_matrix([[5, 1, 0], [2, 8, 1], [0, 1, 6]], LABELS, tmp_path / "plots" / "cm.png")
    assert path.exists()
    assert path.stat().st_size > 0


def test_metrics_json_roundtrip_and_missing_file(tmp_path):
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS)
    path = save_metrics(m, tmp_path / "models" / "metrics.json")
    assert load_metrics(path) == m

    with pytest.raises(FileNotFoundError, match="python -m src.evaluate"):
        load_metrics(tmp_path / "missing.json")


@pytest.mark.skipif(
    not (
        config.METRICS_PATH.exists()
        and config.LOGREG_PATH.exists()
        and config.VECTORIZER_PATH.exists()
        and config.TEST_DATA_PATH.exists()
    ),
    reason="run python -m src.features, src.train and src.evaluate first",
)
def test_tc13_metrics_json_matches_sklearn_recomputation():
    saved = load_metrics()
    _, test_df = load_split()
    model = load_model()
    x_test = transform_texts(load_vectorizer(), test_df[config.CLEAN_TEXT_COLUMN].astype(str))

    y_true = test_df[config.LABEL_COLUMN].astype(str).tolist()
    y_pred = model.predict(x_test)

    assert saved["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred), abs=1e-5)
    assert saved["macro_f1"] == pytest.approx(f1_score(y_true, y_pred, average="macro"), abs=1e-5)
    assert saved["confusion_matrix"] == confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    assert sum(sum(row) for row in saved["confusion_matrix"]) == len(test_df)
    assert saved["test_rows"] == len(test_df)