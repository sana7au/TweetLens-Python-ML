"""Train/test split and TF-IDF features for TweetLens (module M05).

What this module does (Section 13, Day 2 Hour 1 of the plan):
  1. Create a stratified 80/20 split of data/processed/clean.csv with seed 42.
  2. Build a TF-IDF vectorizer (unigrams + bigrams, 10,000 features, min_df 2,
     sublinear term frequency).
  3. Fit the vectorizer on the TRAINING set only (no data leakage), transform both
     sets, and save the split and the vectorizer.

Run `python -m src.features` from the project root.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src import config


# ---------------------------------------------------------------------------
# Loading and splitting
# ---------------------------------------------------------------------------
def load_clean_data(path: Path | str = config.CLEAN_DATA_PATH) -> pd.DataFrame:
    """Read the cleaned dataset built by `python -m src.preprocess`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.preprocess")

    # keep_default_na=False stops pandas from turning a tweet such as "null" into NaN
    df = pd.read_csv(path, keep_default_na=False)

    for column in (config.CLEAN_TEXT_COLUMN, config.LABEL_COLUMN):
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found in {path.name}. Columns: {list(df.columns)}")

    usable = (df[config.CLEAN_TEXT_COLUMN].astype(str).str.strip() != "") & (
        df[config.LABEL_COLUMN].astype(str).str.strip() != ""
    )
    return df.loc[usable].reset_index(drop=True)


def make_split(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split. Class proportions match in both parts."""
    if config.LABEL_COLUMN not in df.columns:
        raise KeyError(f"Label column '{config.LABEL_COLUMN}' not found. Columns: {list(df.columns)}")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[config.LABEL_COLUMN],
        random_state=seed,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def class_proportions(df: pd.DataFrame) -> pd.Series:
    """Share of each class in percent, sorted by class name."""
    return (df[config.LABEL_COLUMN].value_counts(normalize=True) * 100).sort_index()


def proportion_gap(
    full: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """Compare class shares of train and test with the full data (TC10).

    Returns a table (percent per class) and the largest absolute difference in
    percentage points.
    """
    table = pd.DataFrame(
        {
            "full": class_proportions(full),
            "train": class_proportions(train),
            "test": class_proportions(test),
        }
    ).fillna(0.0)
    differences = table[["train", "test"]].sub(table["full"], axis=0).abs()
    return table.round(2), float(differences.to_numpy().max())


# ---------------------------------------------------------------------------
# TF-IDF vectorizer
# ---------------------------------------------------------------------------
def build_vectorizer() -> TfidfVectorizer:
    """Create an UNFITTED vectorizer with the settings from the plan."""
    return TfidfVectorizer(**config.TFIDF_PARAMS)


def fit_vectorizer(train_texts) -> TfidfVectorizer:
    """Fit the vectorizer on training texts ONLY.

    The vocabulary and the IDF weights come from the training data alone. Fitting
    on the test set (or on all data) would leak information into the evaluation.
    """
    vectorizer = build_vectorizer()
    vectorizer.fit(train_texts)
    return vectorizer


def transform_texts(vectorizer: TfidfVectorizer, texts):
    """Turn texts into a sparse TF-IDF matrix (rows = texts, columns = vocabulary)."""
    return vectorizer.transform(texts)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def save_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_path: Path | str = config.TRAIN_DATA_PATH,
    test_path: Path | str = config.TEST_DATA_PATH,
) -> None:
    """Save the split as CSV so every later module uses exactly the same rows."""
    for df, path in ((train_df, Path(train_path)), (test_df, Path(test_path))):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")


def load_split(
    train_path: Path | str = config.TRAIN_DATA_PATH,
    test_path: Path | str = config.TEST_DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the saved train and test tables."""
    train_path, test_path = Path(train_path), Path(test_path)
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m src.features")
    return (
        pd.read_csv(train_path, keep_default_na=False),
        pd.read_csv(test_path, keep_default_na=False),
    )


def save_vectorizer(vectorizer: TfidfVectorizer, path: Path | str = config.VECTORIZER_PATH) -> Path:
    """Save the fitted vectorizer with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, path)
    return path


def load_vectorizer(path: Path | str = config.VECTORIZER_PATH) -> TfidfVectorizer:
    """Load the saved vectorizer."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.features")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def build_features(save: bool = True) -> dict[str, Any]:
    """Split, fit TF-IDF on train only, transform both sets, optionally save."""
    df = load_clean_data()
    train_df, test_df = make_split(df)

    vectorizer = fit_vectorizer(train_df[config.CLEAN_TEXT_COLUMN])
    x_train = transform_texts(vectorizer, train_df[config.CLEAN_TEXT_COLUMN])
    x_test = transform_texts(vectorizer, test_df[config.CLEAN_TEXT_COLUMN])

    table, gap = proportion_gap(df, train_df, test_df)

    if save:
        save_split(train_df, test_df)
        save_vectorizer(vectorizer)

    terms = vectorizer.get_feature_names_out()
    return {
        "rows_total": len(df),
        "rows_train": len(train_df),
        "rows_test": len(test_df),
        "shape_train": x_train.shape,
        "shape_test": x_test.shape,
        "vocab_size": len(terms),
        "bigram_terms": int(sum(" " in term for term in terms)),
        "density_pct": float(x_train.nnz / (x_train.shape[0] * x_train.shape[1]) * 100),
        "proportions": table,
        "gap_pp": gap,
    }


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_notes(r: dict[str, Any]) -> None:
    """Write (or replace) the '## Day 2 Features' section of docs/report_notes.md."""
    test_pct = round(config.TEST_SIZE * 100)
    params = config.TFIDF_PARAMS
    verdict = "PASS" if r["gap_pp"] <= config.SPLIT_TOLERANCE_PP else "FAIL"

    lines = [
        "## Day 2 Features (written by python -m src.features)",
        f"- Split: stratified {100 - test_pct}/{test_pct}, seed {config.RANDOM_SEED}; "
        f"train {r['rows_train']:,} rows, test {r['rows_test']:,} rows (total {r['rows_total']:,})",
        f"- TF-IDF: ngram_range {params['ngram_range']}, max_features {params['max_features']:,}, "
        f"min_df {params['min_df']}, sublinear_tf {params['sublinear_tf']}",
        f"- Vocabulary size: {r['vocab_size']:,} terms, of which {r['bigram_terms']:,} are bigrams",
        f"- Matrix shapes: train {r['shape_train']}, test {r['shape_test']}; "
        f"train matrix density {r['density_pct']:.3f}%",
        "- Vectorizer fitted on the training split only (TC09); test-only words are ignored",
        f"- Largest class-share gap between train/test and full data: {r['gap_pp']:.3f} percentage points "
        f"(limit {config.SPLIT_TOLERANCE_PP}) -> {verdict} (TC10)",
        "- Class shares in percent:",
    ]
    for label, row in r["proportions"].iterrows():
        lines.append(f"  - {label}: full {row['full']:.2f}, train {row['train']:.2f}, test {row['test']:.2f}")
    lines.append("- Files: data/processed/train.csv, data/processed/test.csv, models/vectorizer.joblib")

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 2 Features.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    try:
        result = build_features(save=True)
    except FileNotFoundError as error:
        print(error)
        raise SystemExit(1)

    print("=== Split ===")
    print(f"Total rows : {result['rows_total']:,}")
    print(f"Train rows : {result['rows_train']:,}")
    print(f"Test rows  : {result['rows_test']:,}")
    print("\n=== TF-IDF matrices (rows x vocabulary) ===")
    print(f"X_train shape : {result['shape_train']}")
    print(f"X_test shape  : {result['shape_test']}")
    print(f"Vocabulary    : {result['vocab_size']:,} terms ({result['bigram_terms']:,} bigrams)")
    print(f"Train density : {result['density_pct']:.3f}%")
    print("\n=== Class shares in percent (TC10) ===")
    print(result["proportions"].to_string())
    verdict = "PASS" if result["gap_pp"] <= config.SPLIT_TOLERANCE_PP else "FAIL"
    print(f"\nLargest gap: {result['gap_pp']:.3f} percentage points (limit {config.SPLIT_TOLERANCE_PP}) -> {verdict}")
    print(f"\nSaved: {config.TRAIN_DATA_PATH}")
    print(f"Saved: {config.TEST_DATA_PATH}")
    print(f"Saved: {config.VECTORIZER_PATH}")

    _write_notes(result)
    print(f"Notes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()