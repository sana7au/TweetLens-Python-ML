"""Model training for TweetLens (module M06: Logistic Regression).

What this module does (Section 4 and Section 13, Day 2 Hour 2 of the plan):
  1. Load the saved train split and the saved TF-IDF vectorizer (from M05).
  2. Run 5-fold cross-validation over a small C grid on the TRAINING split only.
  3. Train the final Logistic Regression (multinomial, class_weight='balanced')
     with the best C on the full training split and save it.

The test split is not used here. It is touched once, in src/evaluate.py (M07).
Hour 4 (M08) adds KNN, Decision Tree and ANN to this same file.

Run `python -m src.train` from the project root.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src import config
from src.features import build_vectorizer, load_split, load_vectorizer, transform_texts


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------
def build_logreg(c_value: float = 1.0) -> LogisticRegression:
    """Create an UNFITTED multinomial Logistic Regression.

    With three classes and the default lbfgs solver, scikit-learn fits one
    multinomial (softmax) model. L2 regularization strength is controlled by C
    (smaller C = stronger regularization). class_weight='balanced' gives the
    minority classes (neutral, positive) a larger weight, because negative tweets
    are about 63% of the data.
    """
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=config.LOGREG_MAX_ITER,
        random_state=config.RANDOM_SEED,
    )


# ---------------------------------------------------------------------------
# Cross-validation (training split only)
# ---------------------------------------------------------------------------
def cross_validate_c(
    texts: Sequence[str],
    labels: Sequence[str],
    c_grid: Sequence[float] = config.LOGREG_C_GRID,
    folds: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> tuple[float, pd.DataFrame]:
    """Pick the best C with stratified k-fold cross-validation (scored by macro-F1).

    A Pipeline (TF-IDF + Logistic Regression) is used, so inside every fold the
    vectorizer is fitted on that fold's training part only. The validation part of
    the fold is never seen by the vectorizer, which keeps the cross-validation
    free of leakage. Macro-F1 is used because accuracy alone is misleading when
    negative tweets are the majority class.

    Returns (best C, table with one row per C value).
    """
    pipeline = Pipeline(
        [
            ("tfidf", build_vectorizer()),
            ("clf", build_logreg()),
        ]
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline,
        param_grid={"clf__C": list(c_grid)},
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=False,  # the final model is trained separately on the saved vectorizer
    )
    search.fit(list(texts), list(labels))

    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(
        {
            "C": results["param_clf__C"].astype(float),
            "cv_macro_f1_mean": results["mean_test_score"].round(4),
            "cv_macro_f1_std": results["std_test_score"].round(4),
        }
    )
    # idxmax returns the first maximum, so on a tie the smaller C (stronger regularization) wins
    best_c = float(table.loc[table["cv_macro_f1_mean"].idxmax(), "C"])
    return best_c, table


# ---------------------------------------------------------------------------
# Final training, saving and loading
# ---------------------------------------------------------------------------
def train_logreg_model(x_train, y_train, c_value: float) -> LogisticRegression:
    """Train the final Logistic Regression on the full training matrix."""
    model = build_logreg(c_value)
    model.fit(x_train, y_train)
    return model


def save_model(model, path: Path | str) -> Path:
    """Save a trained model with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path | str = config.LOGREG_PATH):
    """Load a saved model."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.train")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Full pipeline for the primary model
# ---------------------------------------------------------------------------
def train_primary(save: bool = True) -> dict[str, Any]:
    """Cross-validate C, train the final Logistic Regression and (optionally) save it."""
    train_df, _ = load_split()          # the test table is loaded but never used here
    vectorizer = load_vectorizer()

    texts = train_df[config.CLEAN_TEXT_COLUMN].astype(str)
    labels = train_df[config.LABEL_COLUMN].astype(str)

    best_c, cv_table = cross_validate_c(texts, labels)

    started = time.perf_counter()
    x_train = transform_texts(vectorizer, texts)
    model = train_logreg_model(x_train, labels, best_c)
    train_seconds = time.perf_counter() - started

    best_row = cv_table.loc[cv_table["C"] == best_c].iloc[0]
    info = {
        "best_C": best_c,
        "cv_folds": config.CV_FOLDS,
        "cv_scoring": "f1_macro",
        "cv_macro_f1_mean": float(best_row["cv_macro_f1_mean"]),
        "cv_macro_f1_std": float(best_row["cv_macro_f1_std"]),
        "train_seconds": round(train_seconds, 3),
        "train_rows": int(len(train_df)),
        "n_features": int(x_train.shape[1]),
        "classes": [str(c) for c in model.classes_],
        "iterations_used": int(np.max(model.n_iter_)),
    }

    if save:
        save_model(model, config.LOGREG_PATH)
        config.CV_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv_table.to_csv(config.CV_RESULTS_PATH, index=False)
        config.LOGREG_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    return {"model": model, "cv_table": cv_table, "info": info, "x_train": x_train}


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_notes(cv_table: pd.DataFrame, info: dict[str, Any]) -> None:
    """Write (or replace) the '## Day 2 Logistic Regression' section of docs/report_notes.md."""
    lines = [
        "## Day 2 Logistic Regression (written by python -m src.train)",
        "- Model: multinomial Logistic Regression, class_weight balanced, L2 regularization, "
        f"max_iter {config.LOGREG_MAX_ITER}, seed {config.RANDOM_SEED}",
        f"- Cross-validation: {info['cv_folds']}-fold stratified on the training split only, "
        "scored by macro-F1; TF-IDF refitted inside every fold (no leakage)",
        f"- C grid: {config.LOGREG_C_GRID}",
        "- CV macro-F1 per C (mean +/- std):",
    ]
    for row in cv_table.itertuples(index=False):
        lines.append(f"  - C = {row.C:g}: {row.cv_macro_f1_mean:.4f} +/- {row.cv_macro_f1_std:.4f}")
    lines += [
        f"- Best C: {info['best_C']:g} (CV macro-F1 {info['cv_macro_f1_mean']:.4f})",
        f"- Final model trained on {info['train_rows']:,} rows, {info['n_features']:,} features; "
        f"training time {info['train_seconds']:.2f} s; solver iterations used {info['iterations_used']}",
        f"- Class order inside the model: {info['classes']}",
        "- Files: models/logreg.joblib, models/logreg_info.json, models/cv_results_logreg.csv",
        "- The test split was not used in this step (it is used once, in evaluate.py)",
    ]

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 2 Logistic Regression.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Running 5-fold cross-validation (this can take 1 to 3 minutes)...")
    try:
        result = train_primary(save=True)
    except FileNotFoundError as error:
        print(error)
        print("Run the earlier steps first: python -m src.preprocess, then python -m src.features")
        raise SystemExit(1)

    cv_table, info, model, x_train = result["cv_table"], result["info"], result["model"], result["x_train"]

    print("\n=== Cross-validation (macro-F1, training split only) ===")
    print(cv_table.to_string(index=False))
    print(f"\nBest C            : {info['best_C']:g}")
    print(f"CV macro-F1       : {info['cv_macro_f1_mean']:.4f} +/- {info['cv_macro_f1_std']:.4f}")
    print(f"Training time     : {info['train_seconds']:.2f} s")
    print(f"Classes (order)   : {info['classes']}")

    # TC11: every row's three probabilities must add up to 1
    sample = x_train[:100]
    sums = model.predict_proba(sample).sum(axis=1)
    print(f"\nTC11 check, 100 rows: min sum {sums.min():.6f}, max sum {sums.max():.6f} "
          f"-> {'PASS' if np.allclose(sums, 1.0) else 'FAIL'}")

    print(f"\nSaved: {config.LOGREG_PATH}")
    print(f"Saved: {config.LOGREG_INFO_PATH}")
    print(f"Saved: {config.CV_RESULTS_PATH}")

    _write_notes(cv_table, info)
    print(f"Notes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()