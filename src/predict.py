"""Prediction for TweetLens (module M09).

What this module does (Section 13, Day 3 Hour 1 of the plan):
  1. Load the vectorizer and the saved models once and keep them in memory.
  2. predict_dataframe: classify a table of tweets and add the columns
     sentiment, confidence, prob_negative, prob_neutral, prob_positive.
  3. predict_text: classify one typed tweet (Live Predictor page, FR-22).
  4. Choose the model by name: Logistic Regression, KNN, Decision Tree or ANN (FR-11).

Cleaning uses the same function as training (src.preprocess.clean_text) and
features use the saved vectorizer, so uploaded tweets are processed exactly like
the training tweets. The label is the class with the highest probability and the
confidence is that probability, so label and confidence always agree.

Run `python -m src.predict` from the project root for a demo, TC11/TC12 checks and a speed test.
"""

from __future__ import annotations

import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src import config
from src.features import load_split, load_vectorizer, transform_texts
from src.preprocess import clean_text
from src.train import load_model

# Loaded artifacts stay in memory, so the files are read once, not on every prediction.
# (The Streamlit pages will additionally wrap these functions in st.cache_resource.)
_CACHE: dict[str, Any] = {}

DEMO_TWEETS = [
    ("clearly positive", "Thank you so much, great flight and a wonderful crew!"),
    ("clearly negative", "Worst airline ever. My bag is lost and the flight was delayed again!!"),
    ("neutral", "What time does the flight to Dallas leave tomorrow?"),
]


# ---------------------------------------------------------------------------
# Loading (once)
# ---------------------------------------------------------------------------
def get_vectorizer():
    """Return the saved TF-IDF vectorizer (loaded on first use, then cached)."""
    if "vectorizer" not in _CACHE:
        _CACHE["vectorizer"] = load_vectorizer()
    return _CACHE["vectorizer"]


def get_model(name: str = config.DEFAULT_MODEL):
    """Return a saved model by its display name (loaded on first use, then cached)."""
    if name not in config.MODEL_FILES:
        raise ValueError(f"Unknown model '{name}'. Choose one of: {', '.join(config.MODEL_FILES)}.")
    key = f"model:{name}"
    if key not in _CACHE:
        _CACHE[key] = load_model(config.MODEL_FILES[name])
    return _CACHE[key]


def available_models() -> list[str]:
    """Names of the models whose files exist, default model first (used by the model selector).

    On a deployment that only contains the Logistic Regression file, the selector
    will simply show that one model instead of failing.
    """
    return [name for name, path in config.MODEL_FILES.items() if path.exists()]


def clear_cache() -> None:
    """Forget the loaded artifacts (they are loaded again on next use)."""
    _CACHE.clear()


# ---------------------------------------------------------------------------
# Core scoring
# ---------------------------------------------------------------------------
def _score(clean_texts: Sequence[str], model, vectorizer) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, probabilities) with probabilities in the order config.CLASS_ORDER."""
    classes = [str(c) for c in model.classes_]
    if set(classes) != set(config.CLASS_ORDER):
        raise ValueError(f"The model must have exactly the classes {config.CLASS_ORDER}, but has {classes}.")
    if model.n_features_in_ != len(vectorizer.vocabulary_):
        raise ValueError(
            "The saved model and vectorizer do not match. Run: python -m src.train"
        )

    matrix = transform_texts(vectorizer, clean_texts)
    order = [classes.index(label) for label in config.CLASS_ORDER]
    proba = np.asarray(model.predict_proba(matrix))[:, order]
    labels = np.asarray(config.CLASS_ORDER, dtype=object)[proba.argmax(axis=1)]
    return labels, proba


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------
def predict_dataframe(
    df: pd.DataFrame,
    model_name: str = config.DEFAULT_MODEL,
    *,
    model=None,
    vectorizer=None,
    text_column: str = config.CLEAN_TEXT_COLUMN,
) -> pd.DataFrame:
    """Classify every row of a table and return a copy with the prediction columns added.

    The table needs a 'clean_text' column (made by preprocess_dataframe). If it only
    has the raw 'text' column, the text is cleaned here with the same function.
    Added columns: sentiment, confidence, prob_negative, prob_neutral, prob_positive.
    Calling it again with another model replaces these columns. Row count never changes.

    Rows with empty text cannot be classified, so they raise a ValueError. The upload
    pipeline removes them first, which is what preprocess_dataframe does.
    `model` and `vectorizer` can be passed in directly (used by the tests).
    """
    work = df.reset_index(drop=True).copy()

    if text_column not in work.columns:
        if text_column == config.CLEAN_TEXT_COLUMN and config.TEXT_COLUMN in work.columns:
            work[text_column] = work[config.TEXT_COLUMN].map(clean_text)
        else:
            raise KeyError(f"Column '{text_column}' not found. Columns: {list(work.columns)}")

    if work.empty:
        work[config.SENTIMENT_COLUMN] = pd.Series(dtype="object")
        work[config.CONFIDENCE_COLUMN] = pd.Series(dtype="float64")
        for column in config.PROBABILITY_COLUMNS:
            work[column] = pd.Series(dtype="float64")
        return work

    texts = work[text_column].fillna("").astype(str)
    blank = int((texts.str.strip() == "").sum())
    if blank:
        raise ValueError(
            f"{blank} rows have empty text and cannot be classified. "
            "Run src.preprocess.preprocess_dataframe first, it removes them."
        )

    if model is None:
        model = get_model(model_name)
    if vectorizer is None:
        vectorizer = get_vectorizer()

    labels, proba = _score(texts, model, vectorizer)

    work[config.SENTIMENT_COLUMN] = labels
    work[config.CONFIDENCE_COLUMN] = proba.max(axis=1)
    for i, column in enumerate(config.PROBABILITY_COLUMNS):
        work[column] = proba[:, i]
    return work


# ---------------------------------------------------------------------------
# Single-text prediction (Live Predictor)
# ---------------------------------------------------------------------------
def predict_text(
    text: str,
    model_name: str = config.DEFAULT_MODEL,
    *,
    model=None,
    vectorizer=None,
) -> dict[str, Any]:
    """Classify one tweet typed by the user.

    Returns a dict with the label, the confidence and the three probabilities.
    Problems raise ValueError with a message the page can show directly (TC21):
    empty text asks for text, very long text is refused, and text that contains
    only links or @mentions has no words left after cleaning.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please type a tweet first.")
    if len(text) > config.MAX_SINGLE_TEXT_CHARS:
        raise ValueError(
            f"The text is too long ({len(text):,} characters). The limit is {config.MAX_SINGLE_TEXT_CHARS:,}."
        )

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(
            "The text has no words to analyze after cleaning (links and @mentions are removed)."
        )

    result = predict_dataframe(
        pd.DataFrame({config.CLEAN_TEXT_COLUMN: [cleaned]}),
        model_name,
        model=model,
        vectorizer=vectorizer,
    )
    row = result.iloc[0]
    return {
        "text": text,
        "clean_text": cleaned,
        "model": model_name,
        "sentiment": str(row[config.SENTIMENT_COLUMN]),
        "confidence": float(row[config.CONFIDENCE_COLUMN]),
        "probabilities": {
            label: float(row[config.PROBABILITY_PREFIX + label]) for label in config.CLASS_ORDER
        },
    }


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_notes(
    names: list[str],
    load_seconds: float,
    rows: int,
    timings: dict[str, float],
    demo_rows: list[tuple[str, str, str, float]],
    tc12: bool,
    tc11: bool,
) -> None:
    """Write (or replace) the '## Day 3 Prediction' section of docs/report_notes.md."""
    lines = [
        "## Day 3 Prediction (written by python -m src.predict)",
        f"- Models available for prediction: {', '.join(names)} (default: {config.DEFAULT_MODEL})",
        f"- Vectorizer and {len(names)} models loaded once in {load_seconds:.2f} s and cached in memory",
        f"- Columns added to a table: {config.SENTIMENT_COLUMN}, {config.CONFIDENCE_COLUMN}, "
        f"{', '.join(config.PROBABILITY_COLUMNS)}",
        "- Label = class with the highest probability; confidence = that probability",
        "- Uploaded text is cleaned with the same clean_text function and the same saved TF-IDF vectorizer as training",
        f"- TC12 (hand-written tweets, {config.DEFAULT_MODEL}): {'PASS' if tc12 else 'FAIL'}",
        f"- TC11 ({rows:,} rows, every model, three probabilities sum to 1): {'PASS' if tc11 else 'FAIL'}",
        f"- Speed, {rows:,} raw tweets cleaned and classified end to end (model loading excluded):",
    ]
    for name, seconds in timings.items():
        lines.append(f"  - {name}: {seconds:.2f} s")
    lines.append(f"- Hand-written examples with {config.DEFAULT_MODEL} (kind: label, confidence):")
    for kind, name, sentiment, confidence in demo_rows:
        if name == config.DEFAULT_MODEL:
            lines.append(f"  - {kind}: {sentiment}, {confidence:.2f}")

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 3 Prediction.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Tweets contain emojis; make sure printing them cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    names = available_models()
    if config.DEFAULT_MODEL not in names:
        print(f"The default model file is missing: {config.MODEL_FILES[config.DEFAULT_MODEL]}")
        print("Run: python -m src.train")
        raise SystemExit(1)

    try:
        started = time.perf_counter()
        get_vectorizer()
        for name in names:
            get_model(name)
        load_seconds = time.perf_counter() - started
        _, test_df = load_split()
    except (FileNotFoundError, ValueError) as error:
        print(error)
        raise SystemExit(1)

    print(f"Available models: {', '.join(names)}")
    print(f"Loaded vectorizer and {len(names)} models in {load_seconds:.2f} s (cached from now on)")

    # --- Single-tweet predictions (TC12) -----------------------------------
    print("\n=== Single-tweet predictions ===")
    demo_rows: list[tuple[str, str, str, float]] = []
    for kind, tweet in DEMO_TWEETS:
        print(f"\n[{kind}] {tweet}")
        for name in names:
            result = predict_text(tweet, name)
            shown = {label: round(p, 3) for label, p in result["probabilities"].items()}
            print(f"  {name:<20s} {result['sentiment']:<9s} confidence {result['confidence']:.2f}  {shown}")
            demo_rows.append((kind, name, result["sentiment"], result["confidence"]))

    default_labels = {kind: sentiment for kind, name, sentiment, _ in demo_rows if name == config.DEFAULT_MODEL}
    tc12 = default_labels["clearly positive"] == "positive" and default_labels["clearly negative"] == "negative"
    print(f"\nTC12 check ({config.DEFAULT_MODEL}): positive tweet -> {default_labels['clearly positive']}, "
          f"negative tweet -> {default_labels['clearly negative']} -> {'PASS' if tc12 else 'FAIL'}")

    # --- Batch prediction, TC11 and speed ----------------------------------
    batch = test_df[[config.TEXT_COLUMN]].head(config.SPEED_TEST_ROWS)  # raw text only: cleaning is included in the time
    print(f"\n=== Batch prediction of {len(batch):,} raw tweets (cleaning + TF-IDF + prediction) ===")
    timings: dict[str, float] = {}
    tc11 = True
    sample = None
    for name in names:
        started = time.perf_counter()
        result = predict_dataframe(batch, name)
        timings[name] = time.perf_counter() - started

        sums = result[config.PROBABILITY_COLUMNS].sum(axis=1)
        ok = bool(np.allclose(sums, 1.0))
        tc11 = tc11 and ok
        print(f"{name:<20s} {timings[name]:6.2f} s   probabilities sum to 1: {'PASS' if ok else 'FAIL'}")
        if name == config.DEFAULT_MODEL:
            sample = result

    verdict = "OK" if timings[config.DEFAULT_MODEL] <= 3.0 else "slower than the 3 s guide in the plan"
    print(f"\n{config.DEFAULT_MODEL}: {timings[config.DEFAULT_MODEL]:.2f} s for {len(batch):,} rows -> {verdict}")

    if sample is not None:
        columns = [config.SENTIMENT_COLUMN, config.CONFIDENCE_COLUMN, *config.PROBABILITY_COLUMNS]
        print(f"\n=== First 5 rows of the output ({config.DEFAULT_MODEL}) ===")
        print(sample[columns].head(5).round(3).to_string())

    _write_notes(names, load_seconds, len(batch), timings, demo_rows, tc12, tc11)
    print(f"\nNotes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()