"""Dashboard calculations for TweetLens (module M15).

What this module does (Section 13, Day 4 Hour 3 of the plan):
  1. filter_tweets: filter a predicted table by sentiment, confidence range and keyword
     (FR-13). The same filtered table feeds the KPI cards, the charts and the tweet table,
     so every view updates together (FR-28).
  2. percentages / sentiment_summary / kpis: counts and percentages per class. The
     percentages always add up to exactly 100.0 (TC19).
  3. table_view: the searchable tweet table (FR-14), optionally sorted by confidence.

The table must come from src.predict.predict_dataframe (columns sentiment and confidence).
"""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd

from src import config

_EDGE = 1e-9  # tolerance so that a slider value such as 0.8 includes a confidence of 0.8


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def filter_tweets(
    df: pd.DataFrame,
    sentiments: Sequence[str] | None = None,
    confidence_range: tuple[float, float] = config.DEFAULT_CONFIDENCE_RANGE,
    keyword: str | None = None,
) -> pd.DataFrame:
    """Return the rows that match all three filters (a new table with a fresh index).

    sentiments        classes to keep; None keeps all, an empty list keeps nothing
    confidence_range  (low, high), both ends included; the order of the two values does not matter
    keyword           case-insensitive text search, spaces at both ends ignored, matched literally
                      (characters such as ? or ( are normal characters, not patterns). The original
                      'text' column is searched, or 'clean_text' if the table has no 'text' column.
    """
    for column in (config.SENTIMENT_COLUMN, config.CONFIDENCE_COLUMN):
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found. Run predict_dataframe first.")

    work = df.reset_index(drop=True)
    mask = pd.Series(True, index=work.index)

    if sentiments is not None:
        mask &= work[config.SENTIMENT_COLUMN].astype(str).isin([str(s) for s in sentiments])

    low, high = sorted(float(v) for v in confidence_range)
    confidence = pd.to_numeric(work[config.CONFIDENCE_COLUMN], errors="coerce")
    mask &= confidence.ge(low - _EDGE) & confidence.le(high + _EDGE)

    word = (keyword or "").strip().lower()
    if word:
        column = config.TEXT_COLUMN if config.TEXT_COLUMN in work.columns else config.CLEAN_TEXT_COLUMN
        if column not in work.columns:
            raise KeyError(f"Neither '{config.TEXT_COLUMN}' nor '{config.CLEAN_TEXT_COLUMN}' found.")
        text = work[column].fillna("").astype(str).str.lower()
        mask &= text.str.contains(word, regex=False)

    return work.loc[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Counts, percentages and KPIs
# ---------------------------------------------------------------------------
def percentages(counts: Sequence[int]) -> list[float]:
    """Percent of each count with one decimal, adding up to exactly 100.0.

    Plain rounding can give 99.9 or 100.1. Here every value is first rounded down to a
    tenth of a percent, then the leftover tenths go to the largest remainders (ties go to
    the earlier class). An all-zero input gives zeros.
    """
    values = [int(c) for c in counts]
    total = sum(values)
    if total == 0:
        return [0.0] * len(values)

    units = [value * 1000 for value in values]           # tenths of a percent, times total
    tenths = [unit // total for unit in units]
    remainders = [unit % total for unit in units]
    leftover = 1000 - sum(tenths)
    for index in sorted(range(len(values)), key=lambda i: (-remainders[i], i))[:leftover]:
        tenths[index] += 1
    return [tenth / 10 for tenth in tenths]


def sentiment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per class (always all three): sentiment, count, percent.

    Labels outside negative, neutral and positive are ignored.
    """
    labels = df[config.SENTIMENT_COLUMN].astype(str) if config.SENTIMENT_COLUMN in df.columns else pd.Series(dtype=str)
    counts = [int((labels == label).sum()) for label in config.CLASS_ORDER]
    return pd.DataFrame(
        {"sentiment": config.CLASS_ORDER, "count": counts, "percent": percentages(counts)}
    )


def kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Numbers for the KPI cards and the histogram caption.

    Keys: total, counts, percents (both by class), mean_confidence, median_confidence,
    low_confidence_pct (share of tweets below LOW_CONFIDENCE_LIMIT).
    """
    summary = sentiment_summary(df)
    if config.CONFIDENCE_COLUMN in df.columns:
        confidence = pd.to_numeric(df[config.CONFIDENCE_COLUMN], errors="coerce").dropna()
    else:
        confidence = pd.Series(dtype=float)
    has_values = len(confidence) > 0

    return {
        "total": int(len(df)),
        "counts": dict(zip(summary["sentiment"], summary["count"].astype(int))),
        "percents": dict(zip(summary["sentiment"], summary["percent"])),
        "mean_confidence": round(float(confidence.mean()), 4) if has_values else 0.0,
        "median_confidence": round(float(confidence.median()), 4) if has_values else 0.0,
        "low_confidence_pct": (
            round(float((confidence < config.LOW_CONFIDENCE_LIMIT).mean() * 100), 1) if has_values else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Tweet table
# ---------------------------------------------------------------------------
def table_view(
    df: pd.DataFrame,
    sort: str = config.TABLE_SORT_OPTIONS[0],
    max_rows: int = config.DASHBOARD_TABLE_ROWS,
) -> tuple[pd.DataFrame, int]:
    """Table for the page: columns text, sentiment, confidence. Returns (table, matching rows).

    sort is one of TABLE_SORT_OPTIONS (ties keep the original order). Only the first
    max_rows rows are returned, the second value is the number of rows before that limit.
    """
    if sort not in config.TABLE_SORT_OPTIONS:
        raise ValueError(f"Unknown sort option '{sort}'. Choose one of: {', '.join(config.TABLE_SORT_OPTIONS)}.")

    source = config.TEXT_COLUMN if config.TEXT_COLUMN in df.columns else config.CLEAN_TEXT_COLUMN
    if source not in df.columns:
        raise KeyError(f"Neither '{config.TEXT_COLUMN}' nor '{config.CLEAN_TEXT_COLUMN}' found.")

    table = pd.DataFrame(
        {
            config.TEXT_COLUMN: df[source].fillna("").astype(str).to_numpy(),
            config.SENTIMENT_COLUMN: df[config.SENTIMENT_COLUMN].astype(str).to_numpy(),
            config.CONFIDENCE_COLUMN: pd.to_numeric(df[config.CONFIDENCE_COLUMN], errors="coerce").round(4).to_numpy(),
        }
    )
    if sort == config.TABLE_SORT_OPTIONS[1]:
        table = table.sort_values(config.CONFIDENCE_COLUMN, ascending=False, kind="stable")
    elif sort == config.TABLE_SORT_OPTIONS[2]:
        table = table.sort_values(config.CONFIDENCE_COLUMN, ascending=True, kind="stable")

    total_rows = len(table)
    return table.head(max(0, int(max_rows))).reset_index(drop=True), total_rows