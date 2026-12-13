"""Results download and CSV template for TweetLens (module M18).

What this module does (Section 13, Day 5 Hour 2 of the plan):
  1. results_table / results_csv_bytes: the analyzed tweets as a CSV with the original
     columns plus sentiment and confidence (FR-25, TC23). The internal columns
     clean_text and hashtags are left out.
  2. results_filename: a safe file name for the download.
  3. build_template_csv: a template that shows the expected upload format (FR-31).

The CSV is UTF-8 with a BOM, so Excel shows emojis and accents correctly. Text cells
that start with = + - (or a tab or carriage return) get a leading apostrophe, so
Excel cannot run them as formulas. Tweets that start with @ are replies and stay unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src import config

_FORMULA_START = ("=", "+", "-", "\t", "\r")

_ANALYSIS_COLUMNS = [config.SENTIMENT_COLUMN, config.CONFIDENCE_COLUMN, *config.PROBABILITY_COLUMNS]

# Example rows of the template. They are examples only and must be replaced by real tweets.
TEMPLATE_ROWS = [
    {
        "text": "Great flight and a friendly crew #happy",
        "likes": 12,
        "reposts": 3,
        "created_at": "2026-11-02 09:15:00",
        "tweet_id": 1,
    },
    {
        "text": "Delayed again and nobody tells us anything #delayed",
        "likes": 4,
        "reposts": 1,
        "created_at": "2026-11-02 18:40:00",
        "tweet_id": 2,
    },
    {
        "text": "What time does the flight to Dallas board?",
        "likes": 0,
        "reposts": 0,
        "created_at": "2026-11-03 07:45:00",
        "tweet_id": 3,
    },
]
TEMPLATE_COLUMNS = ["text", "likes", "reposts", "created_at", "tweet_id"]


def _safe_cell(value):
    """Neutralize a text cell that Excel could read as a formula."""
    if isinstance(value, str) and value.startswith(_FORMULA_START):
        return "'" + value
    return value


def results_table(df: pd.DataFrame, include_probabilities: bool = True) -> pd.DataFrame:
    """Analyzed tweets for the download: original columns, then sentiment and confidence.

    The table must come from predict_dataframe. Dates are written as 'YYYY-MM-DD HH:MM:SS'
    (UTC), a missing date as an empty cell. Confidence and probabilities are rounded to 4 decimals.
    The input table is not modified.
    """
    for column in (config.SENTIMENT_COLUMN, config.CONFIDENCE_COLUMN):
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found. Run predict_dataframe first.")

    work = df.reset_index(drop=True).copy()
    original = [
        column
        for column in work.columns
        if column not in _ANALYSIS_COLUMNS and column not in config.EXPORT_HELPER_COLUMNS
    ]
    added = [config.SENTIMENT_COLUMN, config.CONFIDENCE_COLUMN]
    if include_probabilities:
        added += [column for column in config.PROBABILITY_COLUMNS if column in work.columns]

    table = work[original + added].copy()

    for column in original:
        if pd.api.types.is_datetime64_any_dtype(table[column]):
            table[column] = table[column].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    for column in added:
        if column != config.SENTIMENT_COLUMN:
            table[column] = pd.to_numeric(table[column], errors="coerce").round(4)

    for column in original + [config.SENTIMENT_COLUMN]:
        series = table[column]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            table[column] = series.map(_safe_cell)
    return table


def results_csv_bytes(df: pd.DataFrame, include_probabilities: bool = True) -> bytes:
    """The results as CSV bytes (UTF-8 with BOM) for st.download_button."""
    return results_table(df, include_probabilities).to_csv(index=False).encode("utf-8-sig")


def results_filename(source_name: str | None, filtered: bool = False) -> str:
    """Safe download name, for example 'sample_tweets_tweetlens_results.csv'."""
    stem = Path(str(source_name or "")).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "tweets"
    return f"{stem}{'_filtered' if filtered else ''}{config.RESULTS_FILE_SUFFIX}"


def build_template_csv() -> bytes:
    """Template CSV with the expected headers and 3 example rows (UTF-8 with BOM)."""
    table = pd.DataFrame(TEMPLATE_ROWS, columns=TEMPLATE_COLUMNS)
    return table.to_csv(index=False).encode("utf-8-sig")