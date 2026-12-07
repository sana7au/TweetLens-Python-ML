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

import argparse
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config, features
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

    x_train = transform_texts(vectorizer, texts)
    started = time.perf_counter()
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

# ---------------------------------------------------------------------------
# Comparison models (module M08): KNN, Decision Tree, ANN
# ---------------------------------------------------------------------------
def build_knn(k: int = 11) -> KNeighborsClassifier:
    """KNN with cosine distance.

    'brute' search is required for the cosine metric on sparse TF-IDF rows. KNN has
    no real training step (fit only stores the training matrix); the work happens at
    prediction time, when each tweet is compared with every training tweet. That is
    why KNN is slower to predict than the other models.
    """
    return KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute")


def build_decision_tree(max_depth: int | None = 20) -> DecisionTreeClassifier:
    """Decision Tree with balanced class weights and a fixed seed."""
    return DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        random_state=config.RANDOM_SEED,
    )


def build_ann() -> MLPClassifier:
    """ANN (multilayer perceptron): one hidden layer of 128 ReLU units, early stopping.

    With early_stopping=True, 10% of the TRAINING rows are held back internally and
    training stops when the score on them stops improving. MLPClassifier has no
    class_weight option, so this model is trained without class weights.
    """
    return MLPClassifier(
        hidden_layer_sizes=(config.ANN_HIDDEN_UNITS,),
        activation="relu",
        early_stopping=True,
        max_iter=config.ANN_MAX_ITER,
        random_state=config.RANDOM_SEED,
    )


def tune_with_cv(
    estimator,
    param_name: str,
    grid: Sequence,
    texts: Sequence[str],
    labels: Sequence[str],
    folds: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> tuple[Any, pd.DataFrame]:
    """Pick the best value of ONE parameter with stratified k-fold CV (macro-F1).

    Same leak-free method as for Logistic Regression: a Pipeline (TF-IDF + model)
    refits the vectorizer inside every fold. Only training texts are used. On a tie
    the first value in the grid wins. Returns (best value, table with one row per value).
    """
    grid = list(grid)
    pipeline = Pipeline([("tfidf", build_vectorizer()), ("clf", estimator)])
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline,
        param_grid={f"clf__{param_name}": grid},
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=False,
    )
    search.fit(list(texts), list(labels))

    means = np.asarray(search.cv_results_["mean_test_score"], dtype=float)
    stds = np.asarray(search.cv_results_["std_test_score"], dtype=float)
    table = pd.DataFrame(
        {
            "parameter": param_name,
            "value": grid,
            "cv_macro_f1_mean": means.round(4),
            "cv_macro_f1_std": stds.round(4),
        }
    )
    best_value = grid[int(np.argmax(means))]
    return best_value, table


def train_comparison_models(save: bool = True) -> dict[str, Any]:
    """Tune and train KNN and Decision Tree, train the ANN, optionally save all three.

    All models use the same saved train split and the same saved TF-IDF vectorizer as
    Logistic Regression. The test split is not loaded here.
    """
    train_df, _ = load_split()
    vectorizer = load_vectorizer()

    texts = train_df[config.CLEAN_TEXT_COLUMN].astype(str)
    labels = train_df[config.LABEL_COLUMN].astype(str)
    x_train = transform_texts(vectorizer, texts)

    plans = [
        ("KNN", "n_neighbors", config.KNN_K_GRID, build_knn, config.KNN_PATH,
         lambda value: f"k={value}, cosine distance"),
        ("Decision Tree", "max_depth", config.TREE_DEPTH_GRID, build_decision_tree, config.TREE_PATH,
         lambda value: f"max_depth={value}, balanced"),
    ]

    models: dict[str, Any] = {}
    info: dict[str, dict[str, Any]] = {}
    cv_tables: list[pd.DataFrame] = []
    paths: dict[str, Path] = {}

    for name, param, grid, builder, path, describe in plans:
        print(f"  Cross-validating {name} ({param} in {list(grid)})...")
        best_value, table = tune_with_cv(builder(grid[0]), param, grid, texts, labels)
        table.insert(0, "model", name)
        cv_tables.append(table)

        model = builder(best_value)
        started = time.perf_counter()
        model.fit(x_train, labels)
        seconds = time.perf_counter() - started

        best_row = table.loc[table["value"] == best_value].iloc[0]
        models[name], paths[name] = model, path
        info[name] = {
            "setting": describe(best_value),
            "best_value": best_value,
            "cv_macro_f1_mean": float(best_row["cv_macro_f1_mean"]),
            "train_seconds": round(seconds, 3),
        }

    print("  Training ANN (one hidden layer, early stopping)...")
    ann = build_ann()
    started = time.perf_counter()
    ann.fit(x_train, labels)
    seconds = time.perf_counter() - started
    models["ANN"], paths["ANN"] = ann, config.ANN_PATH
    info["ANN"] = {
        "setting": f"{config.ANN_HIDDEN_UNITS} ReLU units, early stopping",
        "iterations_used": int(ann.n_iter_),
        "best_validation_accuracy": round(float(ann.best_validation_score_), 4),
        "train_seconds": round(seconds, 3),
    }

    cv_all = pd.concat(cv_tables, ignore_index=True)

    if save:
        for name, model in models.items():
            save_model(model, paths[name])
        config.COMPARISON_CV_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv_all.to_csv(config.COMPARISON_CV_PATH, index=False)
        config.COMPARISON_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    return {"models": models, "info": info, "cv_table": cv_all, "x_train": x_train}


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_comparison_notes(info: dict[str, dict[str, Any]], cv_table: pd.DataFrame) -> None:
    """Write (or replace) the '## Day 2 Comparison Models' section of docs/report_notes.md."""
    lines = [
        "## Day 2 Comparison Models (written by python -m src.train)",
        "- Same train split and same saved TF-IDF vectorizer as Logistic Regression; "
        "the test split was not used for training or tuning",
        f"- KNN: cosine distance, k chosen from {config.KNN_K_GRID} by {config.CV_FOLDS}-fold CV (macro-F1)",
        f"- Decision Tree: balanced class weights, max_depth chosen from {config.TREE_DEPTH_GRID} "
        f"by {config.CV_FOLDS}-fold CV (macro-F1)",
        f"- ANN (MLPClassifier): one hidden layer of {config.ANN_HIDDEN_UNITS} ReLU units, early stopping; "
        "no class weights (not supported by MLPClassifier)",
        "- CV macro-F1 per setting (mean +/- std):",
    ]
    for row in cv_table.itertuples(index=False):
        lines.append(
            f"  - {row.model}, {row.parameter} = {row.value}: "
            f"{row.cv_macro_f1_mean:.4f} +/- {row.cv_macro_f1_std:.4f}"
        )
    lines.append("- Final models (setting, training time on the full training split):")
    for name, row in info.items():
        extra = f", {row['iterations_used']} iterations" if "iterations_used" in row else ""
        lines.append(f"  - {name}: {row['setting']}, {row['train_seconds']:.2f} s{extra}")
    lines.append(
        "- Files: models/knn.joblib, models/decision_tree.joblib, models/ann.joblib (local only, rebuilt by "
        "python -m src.train), models/comparison_info.json, models/cv_results_comparison.csv"
    )

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 2 Comparison Models.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def _run_primary() -> None:
    """Logistic Regression: cross-validation, final training, saving (Day 2 Hour 2)."""
    print("Running 5-fold cross-validation for Logistic Regression (1 to 3 minutes)...")
    result = train_primary(save=True)
    cv_table, info, model, x_train = result["cv_table"], result["info"], result["model"], result["x_train"]

    print("\n=== Logistic Regression: cross-validation (macro-F1, training split only) ===")
    print(cv_table.to_string(index=False))
    print(f"\nBest C            : {info['best_C']:g}")
    print(f"CV macro-F1       : {info['cv_macro_f1_mean']:.4f} +/- {info['cv_macro_f1_std']:.4f}")
    print(f"Training time     : {info['train_seconds']:.2f} s")
    print(f"Classes (order)   : {info['classes']}")

    # TC11: every row's three probabilities must add up to 1
    sums = model.predict_proba(x_train[:100]).sum(axis=1)
    print(f"\nTC11 check, 100 rows: min sum {sums.min():.6f}, max sum {sums.max():.6f} "
          f"-> {'PASS' if np.allclose(sums, 1.0) else 'FAIL'}")

    print(f"\nSaved: {config.LOGREG_PATH}")
    print(f"Saved: {config.LOGREG_INFO_PATH}")
    print(f"Saved: {config.CV_RESULTS_PATH}")

    _write_notes(cv_table, info)
    print(f"Notes written to {config.NOTES_PATH}")

def _run_comparison() -> None:
    """KNN, Decision Tree and ANN: tuning, training, saving (Day 2 Hour 4)."""
    print("Training the comparison models (KNN, Decision Tree, ANN). This can take several minutes...")
    result = train_comparison_models(save=True)
    models, info, cv_table, x_train = result["models"], result["info"], result["cv_table"], result["x_train"]

    print("\n=== KNN and Decision Tree: cross-validation (macro-F1, training split only) ===")
    print(cv_table.to_string(index=False))

    print("\n=== Final comparison models ===")
    for name, row in info.items():
        print(f"{name:<14s} {row['setting']:<34s} training time {row['train_seconds']:.2f} s")

    # TC11 for every comparison model: probabilities of each row add up to 1
    print()
    for name, model in models.items():
        sums = model.predict_proba(x_train[:100]).sum(axis=1)
        print(f"TC11 check, {name:<13s}: {'PASS' if np.allclose(sums, 1.0) else 'FAIL'}")

    for path in (config.KNN_PATH, config.TREE_PATH, config.ANN_PATH,
                 config.COMPARISON_INFO_PATH, config.COMPARISON_CV_PATH):
        print(f"Saved: {path}")

    _write_comparison_notes(info, cv_table)
    print(f"Notes written to {config.NOTES_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TweetLens models.")
    parser.add_argument(
        "--stage",
        choices=["all", "primary", "comparison"],
        default="all",
        help="all = split + TF-IDF, Logistic Regression, comparison models and evaluation (default); "
             "primary = Logistic Regression only; comparison = KNN, Decision Tree and ANN only",
    )
    args = parser.parse_args()

    try:
        if args.stage == "all":
            print("--- Split and TF-IDF (fitted on the training split only) ---")
            features.main()
        if args.stage in ("all", "primary"):
            print("\n--- Logistic Regression (primary model) ---")
            _run_primary()
        if args.stage in ("all", "comparison"):
            print("\n--- Comparison models ---")
            _run_comparison()

            from src import evaluate  # imported here to avoid a circular import at load time

            print("\n--- Evaluation on the test split ---")
            if args.stage == "all":
                evaluate.main()
            else:
                evaluate.run_comparison_report()
    except FileNotFoundError as error:
        print(error)
        print("Run the earlier steps first: python -m src.preprocess, then python -m src.features")
        raise SystemExit(1)


if __name__ == "__main__":
    main()