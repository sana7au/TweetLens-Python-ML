"""Model evaluation for TweetLens (module M07).

What this module does (Section 13, Day 2 Hour 3 of the plan):
  1. Load the saved test split, vectorizer and Logistic Regression model.
  2. Compute accuracy, per-class precision, recall and F1, macro-F1 and the
     confusion matrix on the TEST split (data the model has never seen).
  3. Save models/metrics.json, a confusion matrix image and the list of
     misclassified tweets.
  4. Print 20 random misclassified tweets for the error analysis.

The generic functions (compute_metrics, evaluate_model, ...) are reused in
Hour 4 (M08) to evaluate KNN, Decision Tree and ANN with exactly the same metrics.

Run `python -m src.evaluate` from the project root.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window (safe on any machine)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src import config
from src.features import load_split, load_vectorizer, transform_texts
from src.train import load_model

# Project palette (Section 9.1 of the plan)
_BG, _CARD, _TEXT, _GRID, _CARAMEL = "#121212", "#262220", "#F5EBE0", "#8A8A8A", "#C68B59"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = config.CLASS_ORDER,
) -> dict[str, Any]:
    """Accuracy, per-class precision/recall/F1, macro averages and confusion matrix.

    Rows of the confusion matrix are the TRUE classes and columns the PREDICTED
    classes, both in the order given by `labels`. zero_division=0 gives 0 (not an
    error) for a class that is never predicted.
    """
    labels = [str(label) for label in labels]
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and have the same length.")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {
        label: {
            "precision": round(float(precision[i]), 6),
            "recall": round(float(recall[i]), 6),
            "f1": round(float(f1[i]), 6),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "test_rows": int(len(y_true)),
        "labels": labels,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(float(precision.mean()), 6),
        "macro_recall": round(float(recall.mean()), 6),
        "macro_f1": round(float(f1.mean()), 6),
        "weighted_f1": round(float(np.average(f1, weights=support)), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model(model, x_test, y_test, labels: Sequence[str] = config.CLASS_ORDER):
    """Predict on the test matrix and compute all metrics. Returns (metrics, predictions)."""
    y_pred = model.predict(x_test)
    return compute_metrics(y_test, y_pred, labels), y_pred


def meets_targets(metrics: dict[str, Any]) -> dict[str, bool]:
    """Compare accuracy and macro-F1 with the targets of objective O3."""
    accuracy_ok = metrics["accuracy"] >= config.TARGET_ACCURACY
    macro_f1_ok = metrics["macro_f1"] >= config.TARGET_MACRO_F1
    return {"accuracy_ok": accuracy_ok, "macro_f1_ok": macro_f1_ok, "all_met": accuracy_ok and macro_f1_ok}


def save_metrics(metrics: dict[str, Any], path: Path | str | None = None) -> Path:
    """Write the metrics dict as JSON."""
    path = Path(config.METRICS_PATH if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def load_metrics(path: Path | str | None = None) -> dict[str, Any]:
    """Read a metrics JSON file."""
    path = Path(config.METRICS_PATH if path is None else path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.evaluate")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Confusion matrix image
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str],
    path: Path | str,
    title: str = "Confusion matrix (test set)",
) -> Path:
    """Save a heatmap. Each cell shows the count and the share of its TRUE class."""
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    shares = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)

    cmap = LinearSegmentedColormap.from_list("tweetlens", [_CARD, _CARAMEL])
    fig, ax = plt.subplots(figsize=(6.5, 5.2), facecolor=_BG)
    ax.set_facecolor(_CARD)
    ax.imshow(shares, cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, color=_TEXT)
    ax.set_yticklabels(labels, color=_TEXT)
    ax.set_xlabel("Predicted class", color=_TEXT)
    ax.set_ylabel("True class", color=_TEXT)
    ax.set_title(title, color=_TEXT, fontsize=13)
    ax.tick_params(colors=_TEXT)
    for spine in ax.spines.values():
        spine.set_color(_GRID)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            colour = "#121212" if shares[i, j] > 0.6 else _TEXT
            ax.text(j, i, f"{cm[i, j]:,}\n({shares[i, j] * 100:.1f}%)",
                    ha="center", va="center", color=colour, fontsize=11)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
def find_misclassified(test_df: pd.DataFrame, y_pred: Sequence[str], confidence=None) -> pd.DataFrame:
    """Return the rows where the prediction differs from the true label."""
    table = test_df.reset_index(drop=True).copy()
    if len(table) != len(y_pred):
        raise ValueError("test_df and y_pred must have the same length.")

    table["predicted"] = [str(p) for p in y_pred]
    if confidence is not None:
        table["confidence"] = np.round(np.asarray(confidence, dtype=float), 4)

    wrong = table[config.LABEL_COLUMN].astype(str) != table["predicted"]
    wanted = ["tweet_id", config.LABEL_COLUMN, "predicted", "confidence",
              config.TEXT_COLUMN, config.CLEAN_TEXT_COLUMN]
    errors = table.loc[wrong, [c for c in wanted if c in table.columns]]
    return errors.rename(columns={config.LABEL_COLUMN: "true_label"}).reset_index(drop=True)


def confusion_pairs(cm: Sequence[Sequence[int]], labels: Sequence[str]) -> list[dict[str, Any]]:
    """Off-diagonal cells (the mistakes), largest first."""
    cm = np.asarray(cm)
    pairs = [
        {"true": labels[i], "predicted": labels[j], "count": int(cm[i, j])}
        for i in range(cm.shape[0])
        for j in range(cm.shape[1])
        if i != j and cm[i, j] > 0
    ]
    return sorted(pairs, key=lambda p: p["count"], reverse=True)


# ---------------------------------------------------------------------------
# Full evaluation of the primary model
# ---------------------------------------------------------------------------
def evaluate_primary(save: bool = True) -> dict[str, Any]:
    """Evaluate the saved Logistic Regression on the saved test split."""
    _, test_df = load_split()
    vectorizer = load_vectorizer()
    model = load_model()

    if model.n_features_in_ != len(vectorizer.vocabulary_):
        raise ValueError(
            "The saved model and vectorizer do not match. Run: python -m src.features, "
            "then python -m src.train, then python -m src.evaluate"
        )

    x_test = transform_texts(vectorizer, test_df[config.CLEAN_TEXT_COLUMN].astype(str))
    y_test = test_df[config.LABEL_COLUMN].astype(str)
    labels = [str(c) for c in model.classes_]

    metrics, y_pred = evaluate_model(model, x_test, y_test, labels)
    confidence = model.predict_proba(x_test).max(axis=1)

    metrics["model"] = "Logistic Regression"
    metrics["n_features"] = int(x_test.shape[1])
    if config.LOGREG_INFO_PATH.exists():
        info = json.loads(config.LOGREG_INFO_PATH.read_text(encoding="utf-8"))
        metrics["best_C"] = info.get("best_C")
    metrics["targets"] = {
        "accuracy": config.TARGET_ACCURACY,
        "macro_f1": config.TARGET_MACRO_F1,
        **meets_targets(metrics),
    }

    errors = find_misclassified(test_df, y_pred, confidence)

    if save:
        save_metrics(metrics)
        plot_confusion_matrix(metrics["confusion_matrix"], labels, config.CONFUSION_MATRIX_IMAGE)
        config.MISCLASSIFIED_PATH.parent.mkdir(parents=True, exist_ok=True)
        errors.to_csv(config.MISCLASSIFIED_PATH, index=False, encoding="utf-8")

    return {"metrics": metrics, "errors": errors, "labels": labels}

# ---------------------------------------------------------------------------
# Comparison of all four models (module M08)
# ---------------------------------------------------------------------------
def load_training_info() -> dict[str, dict[str, Any]]:
    """Training time and setting of every model, read from the files written by src.train."""
    info: dict[str, dict[str, Any]] = {}
    if config.LOGREG_INFO_PATH.exists():
        logreg = json.loads(config.LOGREG_INFO_PATH.read_text(encoding="utf-8"))
        info["Logistic Regression"] = {
            "train_seconds": logreg.get("train_seconds"),
            "setting": f"C={float(logreg['best_C']):g}, balanced" if "best_C" in logreg else "",
        }
    if config.COMPARISON_INFO_PATH.exists():
        info.update(json.loads(config.COMPARISON_INFO_PATH.read_text(encoding="utf-8")))
    return info


def compare_models(
    models: dict[str, Any],
    x_test,
    y_test: Sequence[str],
    train_info: dict[str, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate several fitted models on the same test matrix with the same metrics.

    Returns (one-row-per-model table, full metrics per model). The last column shows
    the macro-F1 difference to Logistic Regression in percentage points (plan rule:
    report it if another model is better by more than 3 points).
    """
    if not models:
        raise ValueError("No models to compare.")
    train_info = train_info or {}
    labels = list(config.CLASS_ORDER)

    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        started = time.perf_counter()
        y_pred = model.predict(x_test)
        predict_seconds = time.perf_counter() - started

        metrics = compute_metrics(y_test, y_pred, labels)
        metrics["model"] = name
        all_metrics[name] = metrics

        info = train_info.get(name, {})
        train_seconds = info.get("train_seconds")
        rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "train_seconds": round(float(train_seconds), 3) if train_seconds is not None else float("nan"),
                "predict_seconds": round(predict_seconds, 3),
                "setting": info.get("setting", ""),
            }
        )

    table = pd.DataFrame(rows)
    baseline_name = config.DEFAULT_MODEL if config.DEFAULT_MODEL in set(table["model"]) else table["model"].iloc[0]
    baseline = float(table.loc[table["model"] == baseline_name, "macro_f1"].iloc[0])
    table["macro_f1_vs_logreg_pp"] = ((table["macro_f1"] - baseline) * 100).round(2)
    return table, all_metrics


def plot_model_comparison(table: pd.DataFrame, path: Path | str) -> Path:
    """Save a two-panel chart: accuracy and macro-F1 (left), training and prediction time (right)."""
    names = [str(n).replace(" ", "\n") for n in table["model"]]
    x = np.arange(len(names))
    width = 0.38

    fig, (ax_quality, ax_time) = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor=_BG)
    for ax in (ax_quality, ax_time):
        ax.set_facecolor(_CARD)
        ax.set_xticks(x)
        ax.set_xticklabels(names, color=_TEXT)
        ax.tick_params(colors=_TEXT)
        ax.grid(axis="y", color=_GRID, alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(_GRID)

    accuracy_bars = ax_quality.bar(x - width / 2, table["accuracy"], width, color=_CARAMEL, label="Accuracy")
    f1_bars = ax_quality.bar(x + width / 2, table["macro_f1"], width, color="#F2D3B8", label="Macro-F1")
    ax_quality.bar_label(accuracy_bars, fmt="%.3f", color=_TEXT, fontsize=9, padding=2)
    ax_quality.bar_label(f1_bars, fmt="%.3f", color=_TEXT, fontsize=9, padding=2)
    ax_quality.set_ylim(0, 1.12)
    ax_quality.set_title("Quality on the test set", color=_TEXT, fontsize=13)
    ax_quality.set_ylabel("Score", color=_TEXT)
    ax_quality.legend(facecolor=_CARD, edgecolor=_GRID, labelcolor=_TEXT, loc="lower right")

    train_values = np.nan_to_num(table["train_seconds"].to_numpy(dtype=float), nan=0.0)
    predict_values = table["predict_seconds"].to_numpy(dtype=float)
    train_bars = ax_time.bar(x - width / 2, train_values, width, color="#A5673F", label="Training time")
    predict_bars = ax_time.bar(x + width / 2, predict_values, width, color=_GRID, label="Prediction time (test set)")
    ax_time.bar_label(train_bars, fmt="%.2f", color=_TEXT, fontsize=9, padding=2)
    ax_time.bar_label(predict_bars, fmt="%.2f", color=_TEXT, fontsize=9, padding=2)
    top = max(float(train_values.max()), float(predict_values.max()), 0.01)
    ax_time.set_ylim(0, top * 1.25)
    ax_time.set_title("Time (seconds)", color=_TEXT, fontsize=13)
    ax_time.set_ylabel("Seconds", color=_TEXT)
    ax_time.legend(facecolor=_CARD, edgecolor=_GRID, labelcolor=_TEXT, loc="upper right")

    fig.suptitle("TweetLens: comparison of the four trained models", color=_TEXT, fontsize=14)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path


def evaluate_comparison(save: bool = True) -> dict[str, Any]:
    """Load the four saved models and compare them on the saved test split."""
    _, test_df = load_split()
    vectorizer = load_vectorizer()

    models: dict[str, Any] = {}
    for name, path in config.MODEL_FILES.items():
        model = load_model(path)
        if model.n_features_in_ != len(vectorizer.vocabulary_):
            raise ValueError(
                f"The saved {name} model and the vectorizer do not match. Run: python -m src.train"
            )
        models[name] = model

    x_test = transform_texts(vectorizer, test_df[config.CLEAN_TEXT_COLUMN].astype(str))
    y_test = test_df[config.LABEL_COLUMN].astype(str)
    table, all_metrics = compare_models(models, x_test, y_test, load_training_info())

    if save:
        config.MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(config.MODEL_COMPARISON_PATH, index=False)
        save_metrics(all_metrics, config.MODEL_METRICS_PATH)
        plot_model_comparison(table, config.COMPARISON_CHART_IMAGE)

    return {"table": table, "metrics": all_metrics}


def _write_comparison_notes(table: pd.DataFrame) -> None:
    """Write (or replace) the '## Day 2 Model Comparison' section of docs/report_notes.md."""
    best = table.loc[table["macro_f1"].idxmax(), "model"]
    lines = [
        "## Day 2 Model Comparison (written by python -m src.evaluate)",
        f"- All four models evaluated once on the same unseen test split ({len(table)} models, "
        f"same TF-IDF features, same metrics)",
        "- Per model (accuracy / macro-F1 / training time / prediction time / setting):",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"  - {row['model']}: {row['accuracy']:.4f} / {row['macro_f1']:.4f} / "
            f"{row['train_seconds']:.2f} s / {row['predict_seconds']:.2f} s / {row['setting']}"
        )
    lines.append(f"- Highest macro-F1: {best}")
    beating = table[table["macro_f1_vs_logreg_pp"] > config.MACRO_F1_REPORT_MARGIN_PP]
    if beating.empty:
        lines.append(
            f"- No model beats Logistic Regression by more than {config.MACRO_F1_REPORT_MARGIN_PP:g} points "
            "of macro-F1, so Logistic Regression stays the app default"
        )
    else:
        for _, row in beating.iterrows():
            lines.append(
                f"- {row['model']} beats Logistic Regression by {row['macro_f1_vs_logreg_pp']:.2f} points of macro-F1: "
                "report this honestly and discuss the trade-off (Logistic Regression stays the default unless the group decides otherwise)"
            )
    lines.append(
        "- Files: models/model_comparison.csv, models/metrics_all_models.json, docs/screenshots/model_comparison.png"
    )

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 2 Model Comparison.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def run_comparison_report() -> None:
    """Evaluate all four models, print the table and save the CSV, JSON, chart and notes."""
    try:
        result = evaluate_comparison(save=True)
    except (FileNotFoundError, ValueError) as error:
        print(f"\nModel comparison skipped: {error}")
        print("Train the comparison models first: python -m src.train")
        return

    table = result["table"]
    shown = table[["model", "accuracy", "macro_f1", "train_seconds", "predict_seconds",
                   "macro_f1_vs_logreg_pp", "setting"]]
    print("\n=== Model comparison (test set) ===")
    print(shown.to_string(index=False, float_format="{:.4f}".format))

    best = table.loc[table["macro_f1"].idxmax(), "model"]
    print(f"\nHighest macro-F1: {best}")
    beating = table[table["macro_f1_vs_logreg_pp"] > config.MACRO_F1_REPORT_MARGIN_PP]
    if beating.empty:
        print(f"Logistic Regression stays the default (no model beats it by more than "
              f"{config.MACRO_F1_REPORT_MARGIN_PP:g} points of macro-F1).")
    else:
        for _, row in beating.iterrows():
            print(f"{row['model']} beats Logistic Regression by {row['macro_f1_vs_logreg_pp']:.2f} points of macro-F1. "
                  "Report this honestly and discuss the trade-off.")

    print(f"\nSaved: {config.MODEL_COMPARISON_PATH}")
    print(f"Saved: {config.MODEL_METRICS_PATH}")
    print(f"Saved: {config.COMPARISON_CHART_IMAGE}")

    _write_comparison_notes(table)
    print(f"Notes written to {config.NOTES_PATH}")
    


# ---------------------------------------------------------------------------
# Loaders for the Model Performance page (module M17)
# ---------------------------------------------------------------------------
_COMPARISON_METRIC_COLUMNS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]


def load_all_metrics() -> dict[str, dict[str, Any]]:
    """Saved metrics of every evaluated model, keyed by display name, registry order first.

    Reads models/metrics_all_models.json (written by the comparison step). If that file is
    missing, the Logistic Regression metrics.json is used alone, so a deployment that ships
    only the primary model still works. Raises FileNotFoundError if neither file exists.
    """
    if config.MODEL_METRICS_PATH.exists():
        data = load_metrics(config.MODEL_METRICS_PATH)
        ordered = {name: data[name] for name in config.MODEL_FILES if name in data}
        ordered.update({name: value for name, value in data.items() if name not in ordered})
        return ordered
    return {config.DEFAULT_MODEL: load_metrics(config.METRICS_PATH)}


def comparison_from_metrics(all_metrics: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """One row per model with accuracy, macro precision/recall/F1 and weighted F1."""
    rows = [
        {"model": name, **{column: metrics[column] for column in _COMPARISON_METRIC_COLUMNS}}
        for name, metrics in all_metrics.items()
    ]
    return pd.DataFrame(rows, columns=["model", *_COMPARISON_METRIC_COLUMNS])


def load_comparison_table() -> pd.DataFrame:
    """The saved models/model_comparison.csv, or a table built from the saved metrics if it is missing."""
    if config.MODEL_COMPARISON_PATH.exists():
        return pd.read_csv(config.MODEL_COMPARISON_PATH)
    return comparison_from_metrics(load_all_metrics())

# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_notes(metrics: dict[str, Any], pairs: list[dict[str, Any]], n_errors: int) -> None:
    """Write (or replace) the '## Day 2 Evaluation' section of docs/report_notes.md."""
    t = metrics["targets"]
    verdict = "MET" if t["all_met"] else "NOT MET (do one tuning pass and record it)"
    lines = [
        "## Day 2 Evaluation (written by python -m src.evaluate)",
        f"- Model: {metrics['model']} (best C {metrics.get('best_C')}), evaluated once on the unseen test split "
        f"({metrics['test_rows']:,} tweets)",
        f"- Accuracy {metrics['accuracy']:.4f} (target {t['accuracy']}) | macro-F1 {metrics['macro_f1']:.4f} "
        f"(target {t['macro_f1']}) | weighted-F1 {metrics['weighted_f1']:.4f} -> targets {verdict}",
        f"- Macro precision {metrics['macro_precision']:.4f} | macro recall {metrics['macro_recall']:.4f}",
        "- Per class (precision / recall / F1 / support):",
    ]
    for label, row in metrics["per_class"].items():
        lines.append(f"  - {label}: {row['precision']:.4f} / {row['recall']:.4f} / {row['f1']:.4f} / {row['support']:,}")
    lines.append(f"- Confusion matrix (rows = true, columns = predicted, order {metrics['labels']}):")
    for label, row in zip(metrics["labels"], metrics["confusion_matrix"]):
        lines.append(f"  - {label}: {row}")
    lines.append(f"- Misclassified tweets: {n_errors:,} of {metrics['test_rows']:,}")
    lines.append("- Most frequent mistakes (true -> predicted: count):")
    for pair in pairs[:4]:
        lines.append(f"  - {pair['true']} -> {pair['predicted']}: {pair['count']:,}")
    lines += [
        "- Files: models/metrics.json, docs/screenshots/confusion_matrix_logreg.png, "
        "data/processed/misclassified_logreg.csv (local only)",
    ]

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 2 Evaluation.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Tweets contain emojis; make sure printing them cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        result = evaluate_primary(save=True)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        raise SystemExit(1)

    metrics, errors, labels = result["metrics"], result["errors"], result["labels"]
    t = metrics["targets"]

    print("=== Test-set results (Logistic Regression) ===")
    print(f"Test tweets  : {metrics['test_rows']:,}")
    print(f"Accuracy     : {metrics['accuracy']:.4f}   (target {t['accuracy']}) -> {'OK' if t['accuracy_ok'] else 'BELOW'}")
    print(f"Macro-F1     : {metrics['macro_f1']:.4f}   (target {t['macro_f1']}) -> {'OK' if t['macro_f1_ok'] else 'BELOW'}")
    print(f"Weighted-F1  : {metrics['weighted_f1']:.4f}")

    print("\n=== Per-class metrics ===")
    print(pd.DataFrame(metrics["per_class"]).T.round(4).to_string())

    print("\n=== Confusion matrix (rows = true, columns = predicted) ===")
    print(pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels).to_string())
    print(f"Matrix total = {int(np.sum(metrics['confusion_matrix'])):,} "
          f"(must equal test size {metrics['test_rows']:,})")

    pairs = confusion_pairs(metrics["confusion_matrix"], labels)
    print("\n=== Most frequent mistakes ===")
    for pair in pairs[:4]:
        print(f"{pair['true']:>9s} -> {pair['predicted']:<9s} {pair['count']:,}")

    n_show = min(config.ERROR_SAMPLE_SIZE, len(errors))
    print(f"\n=== {n_show} random misclassified tweets (of {len(errors):,}) ===")
    sample = errors.sample(n=n_show, random_state=config.RANDOM_SEED) if n_show else errors
    for i, row in enumerate(sample.itertuples(index=False), start=1):
        text = " ".join(str(getattr(row, config.TEXT_COLUMN)).split())
        print(f"{i:>2}. true={row.true_label:<8s} predicted={row.predicted:<8s} confidence={row.confidence:.2f}")
        print(f"    {text}")

    print(f"\nSaved: {config.METRICS_PATH}")
    print(f"Saved: {config.CONFUSION_MATRIX_IMAGE}")
    print(f"Saved: {config.MISCLASSIFIED_PATH}")

    _write_notes(metrics, pairs, len(errors))
    print(f"Notes written to {config.NOTES_PATH}")
    run_comparison_report()


if __name__ == "__main__":
    main()