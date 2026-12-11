"""Engagement analysis for TweetLens (module M11).

What this module does (Section 13, Day 3 Hour 3 of the plan):
  1. normalize_engagement: likes and reposts become whole non-negative numbers
     (invalid values become 0) and an 'engagement' column (likes + reposts) is added.
  2. summarize_engagement: total, mean, median, max and number of non-zero tweets.
  3. engagement_by_sentiment: average engagement per predicted sentiment class.
  4. top_engaged_tweets: the tweets with the highest likes, reposts or likes + reposts.
  5. analyze_engagement: everything the Engagement page needs in one call. When
     neither column exists it returns available = False and a friendly message
     (TC17), never an error.

The table must already use the standard column names 'likes' and 'reposts'
(src.validators.load_and_validate renames aliases such as retweet_count).

Run `python -m src.engagement` from the project root for a demo and the TC16/TC17 checks.
"""

from __future__ import annotations

import re
import sys
import time
from typing import Any

import pandas as pd

from src import config

_INPUT_COLUMNS = (config.LIKES_COLUMN, config.REPOSTS_COLUMN)


# ---------------------------------------------------------------------------
# Normalizing
# ---------------------------------------------------------------------------
def _to_count(series: pd.Series) -> pd.Series:
    """Whole non-negative numbers stay; anything else (text, missing, negative, 1.5) becomes 0."""
    numeric = pd.to_numeric(series, errors="coerce")
    bad = numeric.isna() | (numeric < 0) | ((numeric % 1) != 0)
    return numeric.where(~bad, 0).astype("int64")


def normalize_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with clean likes/reposts columns and an 'engagement' column.

    Only the columns that exist are used. 'engagement' is likes + reposts (or just the
    one column that exists). If neither exists, the table is returned unchanged
    (apart from a reset index).
    """
    work = df.reset_index(drop=True).copy()
    present = [column for column in _INPUT_COLUMNS if column in work.columns]
    for column in present:
        work[column] = _to_count(work[column])
    if present:
        work[config.ENGAGEMENT_COLUMN] = work[present].sum(axis=1).astype("int64")
    return work


def metric_options(df: pd.DataFrame) -> list[str]:
    """Metrics the page can show: the existing columns, plus 'engagement' when both exist.

    The last entry is the default metric. An empty list means engagement is not available.
    """
    present = [column for column in _INPUT_COLUMNS if column in df.columns]
    return present + ([config.ENGAGEMENT_COLUMN] if len(present) == 2 else [])


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def summarize_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """One row per metric: total, mean, median, max and number of tweets above zero (FR-17)."""
    work = normalize_engagement(df)
    rows = []
    for metric in metric_options(work):
        values = work[metric]
        has_rows = len(values) > 0
        rows.append(
            {
                "metric": metric,
                "total": int(values.sum()),
                "mean": round(float(values.mean()), 4) if has_rows else 0.0,
                "median": round(float(values.median()), 4) if has_rows else 0.0,
                "max": int(values.max()) if has_rows else 0,
                "nonzero_tweets": int((values > 0).sum()),
            }
        )
    return pd.DataFrame(rows, columns=config.ENGAGEMENT_SUMMARY_COLUMNS)


def engagement_by_sentiment(
    df: pd.DataFrame, sentiment_column: str = config.SENTIMENT_COLUMN
) -> pd.DataFrame:
    """Average engagement per sentiment class (FR-18).

    Columns: sentiment, tweets, mean_<metric> for every metric of metric_options.
    All three classes are always listed; a class without tweets has 0 tweets and means of 0.
    Without likes/reposts columns an empty table is returned.
    """
    if sentiment_column not in df.columns:
        raise KeyError(f"Column '{sentiment_column}' not found. Run predict_dataframe first.")

    work = normalize_engagement(df)
    metrics = metric_options(work)
    if not metrics:
        return pd.DataFrame(columns=["sentiment", "tweets"])

    labels = work[sentiment_column].astype(str)
    rows = []
    for label in config.CLASS_ORDER:
        part = work[labels == label]
        row: dict[str, Any] = {"sentiment": label, "tweets": len(part)}
        for metric in metrics:
            row[f"mean_{metric}"] = round(float(part[metric].mean()), 4) if len(part) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def top_engaged_tweets(
    df: pd.DataFrame,
    top_n: int = config.DEFAULT_TOP_TWEETS,
    metric: str | None = None,
) -> pd.DataFrame:
    """The most engaged tweets, highest first (FR-19).

    metric is one of metric_options (default: likes + reposts when both exist).
    Ties keep the original row order. Tweets with a value of 0 are not listed.
    Columns: rank, tweet_id (if present), text, sentiment (if present), then the metrics.
    Without likes/reposts columns an empty table is returned.
    """
    work = normalize_engagement(df)
    options = metric_options(work)
    if not options:
        return pd.DataFrame(columns=["rank"])

    metric = options[-1] if metric is None else metric
    if metric not in options:
        raise ValueError(f"Unknown metric '{metric}'. Choose one of: {', '.join(options)}.")

    n = max(1, min(int(top_n), config.MAX_TOP_TWEETS))
    ranked = (
        work[work[metric] > 0]
        .sort_values(metric, ascending=False, kind="stable")
        .head(n)
    )

    keep = [c for c in ("tweet_id", config.TEXT_COLUMN, config.SENTIMENT_COLUMN) if c in work.columns]
    out = ranked[keep + options].reset_index(drop=True)
    out.insert(0, "rank", list(range(1, len(out) + 1)))
    return out


# ---------------------------------------------------------------------------
# Everything the Engagement page needs, in one call
# ---------------------------------------------------------------------------
def analyze_engagement(
    df: pd.DataFrame,
    top_n: int = config.DEFAULT_TOP_TWEETS,
    metric: str | None = None,
) -> dict[str, Any]:
    """Run the full engagement analysis.

    Returns a dict with:
      available       False when there is neither a likes nor a reposts column (TC17)
      message         friendly text for the page when available is False, else ''
      notes           information lines (a missing column, or all values being 0)
      metric_options  metrics for the page's selector (default metric is the last one)
      default_metric  the metric used when none is chosen, or None
      tweets_total    number of rows analyzed
      summary         total / mean / median / max per metric
      by_sentiment    average per sentiment class, or None without a sentiment column
      top             most engaged tweets for the chosen metric
    """
    work = normalize_engagement(df)
    options = metric_options(work)

    if not options:
        return {
            "available": False,
            "message": config.NO_ENGAGEMENT_MESSAGE,
            "notes": [],
            "metric_options": [],
            "default_metric": None,
            "tweets_total": len(work),
            "summary": pd.DataFrame(columns=config.ENGAGEMENT_SUMMARY_COLUMNS),
            "by_sentiment": None,
            "top": pd.DataFrame(columns=["rank"]),
        }

    present = [m for m in options if m != config.ENGAGEMENT_COLUMN]
    notes: list[str] = []
    for column in _INPUT_COLUMNS:
        if column not in work.columns:
            notes.append(f"No {column} column was found, so only {present[0]} is summarized.")
    if len(work) > 0 and int(work[config.ENGAGEMENT_COLUMN].sum()) == 0:
        notes.append("All likes and reposts values are 0, so the engagement charts will be flat.")

    by_sentiment = None
    if config.SENTIMENT_COLUMN in work.columns:
        by_sentiment = engagement_by_sentiment(work)

    return {
        "available": True,
        "message": "",
        "notes": notes,
        "metric_options": options,
        "default_metric": options[-1],
        "tweets_total": len(work),
        "summary": summarize_engagement(work),
        "by_sentiment": by_sentiment,
        "top": top_engaged_tweets(work, top_n, metric),
    }


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_notes(result: dict[str, Any], rows: int, seconds: float, tc16: bool, tc17: bool) -> None:
    """Write (or replace) the '## Day 3 Engagement' section of docs/report_notes.md."""
    lines = [
        "## Day 3 Engagement (written by python -m src.engagement)",
        "- Likes and reposts are normalized to whole non-negative numbers; invalid values become 0",
        "- Engagement of a tweet = likes + reposts (only the columns that exist are added)",
        "- A file without likes and reposts columns gives an information message, not an error",
        f"- TC16 (4 rows with known likes and reposts, totals/means/medians equal hand calculation): "
        f"{'PASS' if tc16 else 'FAIL'}",
        f"- TC17 (no likes or reposts columns gives 'not available', no error): {'PASS' if tc17 else 'FAIL'}",
        f"- Demo on the {rows:,} training tweets (retweet_count mapped to reposts; this dataset has no likes column), "
        f"analysis time {seconds:.3f} s:",
    ]
    for row in result["summary"].to_dict("records"):
        lines.append(
            f"  - {row['metric']}: total {row['total']:,}, mean {row['mean']:.4f}, median {row['median']:g}, "
            f"max {row['max']:,}, tweets above zero {row['nonzero_tweets']:,}"
        )
    for note in result["notes"]:
        lines.append(f"  - Note shown on the page: {note}")
    if result["by_sentiment"] is not None and not result["by_sentiment"].empty:
        mean_columns = [c for c in result["by_sentiment"].columns if c.startswith("mean_")]
        lines.append("  - Average per tweet by predicted sentiment:")
        for row in result["by_sentiment"].to_dict("records"):
            values = ", ".join(f"{c[5:]} {row[c]:.4f}" for c in mean_columns)
            lines.append(f"    - {row['sentiment']}: {row['tweets']:,} tweets, {values}")

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 3 Engagement.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Tweets contain emojis; make sure printing them cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Imported here so the Streamlit pages can use this module without loading scikit-learn
    from src.features import load_clean_data
    from src.predict import predict_dataframe
    from src.validators import map_columns

    try:
        cleaned = load_clean_data()
        mapped, _ = map_columns(cleaned)  # retweet_count -> reposts, like an uploaded file
        labeled = predict_dataframe(mapped)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        raise SystemExit(1)

    started = time.perf_counter()
    result = analyze_engagement(labeled, top_n=config.DEFAULT_TOP_TWEETS)
    seconds = time.perf_counter() - started

    print(f"=== Engagement analysis of {result['tweets_total']:,} tweets ({seconds:.3f} s) ===")
    print(f"Available: {result['available']} | metrics: {result['metric_options']}")
    for note in result["notes"]:
        print(f"Note: {note}")

    if result["available"]:
        print("\n=== Summary ===")
        print(result["summary"].to_string(index=False))
        if result["by_sentiment"] is not None:
            print("\n=== Average per tweet by predicted sentiment ===")
            print(result["by_sentiment"].to_string(index=False))
        print(f"\n=== Top {len(result['top'])} tweets by {result['default_metric']} ===")
        for row in result["top"].to_dict("records"):
            text = " ".join(str(row.get(config.TEXT_COLUMN, "")).split())[:90]
            print(f"{row['rank']:>2}. {row[result['default_metric']]:>4}  {row.get(config.SENTIMENT_COLUMN, ''):<9s} {text}")
    else:
        print(f"\n{result['message']}")

    # TC16: 4 rows with known values, compared with a hand calculation
    # likes 10,0,5,1 -> total 16, mean 4.0, median 3.0 | reposts 2,0,1,1 -> 4, 1.0, 1.0
    # likes + reposts 12,0,6,2 -> total 20, mean 5.0, median 4.0
    tc16_table = summarize_engagement(pd.DataFrame({"likes": [10, 0, 5, 1], "reposts": [2, 0, 1, 1]}))
    actual = {
        row["metric"]: (int(row["total"]), float(row["mean"]), float(row["median"]))
        for row in tc16_table.to_dict("records")
    }
    expected = {"likes": (16, 4.0, 3.0), "reposts": (4, 1.0, 1.0), "engagement": (20, 5.0, 4.0)}
    tc16 = actual == expected
    print(f"\nTC16 check: {actual} -> {'PASS' if tc16 else 'FAIL'}")

    # TC17: no likes or reposts columns -> 'not available' result, no error
    tc17_result = analyze_engagement(pd.DataFrame({config.TEXT_COLUMN: ["a", "b"]}))
    tc17 = (not tc17_result["available"]) and bool(tc17_result["message"]) and tc17_result["summary"].empty
    print(f"TC17 check: available = {tc17_result['available']}, message = '{tc17_result['message']}' "
          f"-> {'PASS' if tc17 else 'FAIL'}")

    _write_notes(result, len(labeled), seconds, tc16, tc17)
    print(f"\nNotes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()