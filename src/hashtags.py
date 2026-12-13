"""Hashtag analysis for TweetLens (module M10).

What this module does (Section 13, Day 3 Hour 2 of the plan):
  1. Extract hashtags from the RAW tweet text with the regular expression of
     src.preprocess (case-insensitive: #A and #a are the same hashtag).
  2. Count and rank them (count_hashtags) and build per-sentiment counts for the
     top hashtags (hashtag_sentiment_counts).
  3. Handle datasets without hashtags: an empty table and a friendly message,
     never an error (analyze_hashtags).

"Trending" here only means most frequent inside the uploaded dataset, not
platform-wide trends (NFR-13).

Counting rule: every occurrence counts. "#A ... #a" in one tweet counts a = 2.
The 'tweets' column also shows in how many different tweets a hashtag appears.

Run `python -m src.hashtags` from the project root for a demo and the TC14/TC15 checks.
"""

from __future__ import annotations

import re
import sys
import time
from collections import Counter
from typing import Any, Sequence

import pandas as pd

from src import config
from src.preprocess import extract_hashtags


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def tweet_hashtags(df: pd.DataFrame) -> list[list[str]]:
    """Return one list of lower-case hashtags (without '#') per row of the table.

    The raw 'text' column is used when it exists (plan: extract from raw text, because
    cleaning removes the '#' sign). If a table only has the 'hashtags' column made by
    preprocess_dataframe, that column is used instead. Missing text gives an empty list.
    """
    if config.TEXT_COLUMN in df.columns:
        return [extract_hashtags(text) for text in df[config.TEXT_COLUMN]]
    if config.HASHTAGS_COLUMN in df.columns:
        values = df[config.HASHTAGS_COLUMN].fillna("").astype(str)
        return [value.split() for value in values]
    raise KeyError(
        f"Neither '{config.TEXT_COLUMN}' nor '{config.HASHTAGS_COLUMN}' found. Columns: {list(df.columns)}"
    )


# ---------------------------------------------------------------------------
# Counting and ranking
# ---------------------------------------------------------------------------
def _count_table(tag_lists: Sequence[Sequence[str]]) -> pd.DataFrame:
    """Rank hashtags by count (highest first); ties are sorted alphabetically."""
    occurrences = Counter(tag for tags in tag_lists for tag in tags)
    tweets = Counter(tag for tags in tag_lists for tag in set(tags))
    rows = [
        {"hashtag": tag, "count": count, "tweets": tweets[tag]}
        for tag, count in occurrences.items()
    ]
    table = pd.DataFrame(rows, columns=config.HASHTAG_COUNT_COLUMNS)
    table = table.astype({"count": "int64", "tweets": "int64"})
    if table.empty:
        return table
    return table.sort_values(["count", "hashtag"], ascending=[False, True]).reset_index(drop=True)


def count_hashtags(df: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
    """Hashtag ranking: columns hashtag, count, tweets. An empty table means no hashtags."""
    table = _count_table(tweet_hashtags(df))
    return table if top_n is None else table.head(max(int(top_n), 0)).reset_index(drop=True)


def _clean_top_n(top_n: int) -> int:
    """Keep the Top-N value inside the slider limits."""
    return max(1, min(int(top_n), config.MAX_TOP_HASHTAGS))


def hashtag_sentiment_counts(
    df: pd.DataFrame,
    top_n: int = config.DEFAULT_TOP_HASHTAGS,
    sentiment_column: str = config.SENTIMENT_COLUMN,
) -> pd.DataFrame:
    """Sentiment split inside the top hashtags (FR-16, stacked bar chart).

    Columns: hashtag, negative, neutral, positive, total. For every hashtag the three
    class counts add up to 'total', which equals its 'count' in count_hashtags
    (the stacked bar totals equal the hashtag counts).
    """
    if sentiment_column not in df.columns:
        raise KeyError(f"Column '{sentiment_column}' not found. Run predict_dataframe first.")

    work = df.reset_index(drop=True)
    tag_lists = tweet_hashtags(work)
    labels = work[sentiment_column].astype(str).tolist()

    pair_counts = Counter(
        (tag, label) for tags, label in zip(tag_lists, labels) for tag in tags
    )
    top = _count_table(tag_lists).head(_clean_top_n(top_n))

    rows = []
    for tag in top["hashtag"]:
        counts = [pair_counts.get((tag, label), 0) for label in config.CLASS_ORDER]
        rows.append([tag, *counts, sum(counts)])
    return pd.DataFrame(rows, columns=["hashtag", *config.CLASS_ORDER, "total"])


def search_hashtags(table: pd.DataFrame, query: str | None) -> pd.DataFrame:
    """Filter a ranking by a search word (case-insensitive, a leading '#' is ignored)."""
    if table.empty:
        return table.copy()
    word = (query or "").strip().lstrip("#").lower()
    if not word:
        return table.copy()
    mask = table["hashtag"].astype(str).str.contains(word, regex=False)
    return table.loc[mask].reset_index(drop=True)

def sentiment_counts_for(
    df: pd.DataFrame,
    hashtags: Sequence[str],
    sentiment_column: str = config.SENTIMENT_COLUMN,
) -> pd.DataFrame:
    """Sentiment split for a chosen list of hashtags, in the order given.

    Columns: hashtag, negative, neutral, positive, total. The page passes the hashtags
    left after the Top-N slider and the search box, so the stacked bars always show
    the same hashtags as the plain bar chart. A hashtag that does not occur gets zeros.
    """
    if sentiment_column not in df.columns:
        raise KeyError(f"Column '{sentiment_column}' not found. Run predict_dataframe first.")

    work = df.reset_index(drop=True)
    tag_lists = tweet_hashtags(work)
    labels = work[sentiment_column].astype(str).tolist()
    pair_counts = Counter(
        (tag, label) for tags, label in zip(tag_lists, labels) for tag in tags
    )

    rows = []
    for tag in hashtags:
        counts = [pair_counts.get((str(tag), label), 0) for label in config.CLASS_ORDER]
        rows.append([str(tag), *counts, sum(counts)])
    return pd.DataFrame(rows, columns=["hashtag", *config.CLASS_ORDER, "total"])
# ---------------------------------------------------------------------------
# Everything the Hashtags page needs, in one call
# ---------------------------------------------------------------------------
def analyze_hashtags(df: pd.DataFrame, top_n: int = config.DEFAULT_TOP_HASHTAGS) -> dict[str, Any]:
    """Run the full hashtag analysis.

    Returns a dict with:
      available     False when the data has no hashtags (TC15)
      message       friendly text for the page when available is False, else ''
      summary       tweets_total, tweets_with_hashtag, share_with_hashtag_pct,
                    total_occurrences, unique_hashtags
      top           top-N ranking (hashtag, count, tweets)
      ranking       the full ranking (used by the search box)
      by_sentiment  top-N sentiment split, or None if there is no sentiment column
                    or no hashtags
    """
    work = df.reset_index(drop=True)
    tag_lists = tweet_hashtags(work)
    ranking = _count_table(tag_lists)

    total = len(work)
    with_tag = sum(1 for tags in tag_lists if tags)
    summary = {
        "tweets_total": total,
        "tweets_with_hashtag": with_tag,
        "share_with_hashtag_pct": round(with_tag / total * 100, 1) if total else 0.0,
        "total_occurrences": sum(len(tags) for tags in tag_lists),
        "unique_hashtags": len(ranking),
    }

    if ranking.empty:
        return {
            "available": False,
            "message": config.NO_HASHTAGS_MESSAGE,
            "summary": summary,
            "top": ranking,
            "ranking": ranking,
            "by_sentiment": None,
        }

    by_sentiment = None
    if config.SENTIMENT_COLUMN in work.columns:
        by_sentiment = hashtag_sentiment_counts(work, top_n)

    return {
        "available": True,
        "message": "",
        "summary": summary,
        "top": ranking.head(_clean_top_n(top_n)).reset_index(drop=True),
        "ranking": ranking,
        "by_sentiment": by_sentiment,
    }


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _write_notes(
    result: dict[str, Any], rows: int, seconds: float, tc14: bool, tc15: bool
) -> None:
    """Write (or replace) the '## Day 3 Hashtags' section of docs/report_notes.md."""
    s = result["summary"]
    lines = [
        "## Day 3 Hashtags (written by python -m src.hashtags)",
        "- Hashtags are extracted from the raw text with a case-insensitive regular expression "
        "(#A and #a are one hashtag); numbers such as #1 are ignored",
        "- Counting rule: every occurrence counts; the 'tweets' column shows in how many tweets a hashtag appears",
        "- 'Trending' means most frequent in the uploaded dataset, not platform-wide trends",
        f"- TC14 (#A, #a, #B gives a = 2, b = 1): {'PASS' if tc14 else 'FAIL'}",
        f"- TC15 (no hashtags gives an empty result and a friendly message): {'PASS' if tc15 else 'FAIL'}",
        f"- Demo on the {rows:,} cleaned training tweets (predicted sentiment from {config.DEFAULT_MODEL}), "
        f"analysis time {seconds:.3f} s:",
        f"  - Tweets with at least one hashtag: {s['tweets_with_hashtag']:,} of {s['tweets_total']:,} "
        f"({s['share_with_hashtag_pct']}%)",
        f"  - Hashtag occurrences: {s['total_occurrences']:,} | unique hashtags: {s['unique_hashtags']:,}",
        "  - Top hashtags (hashtag: count in tweets):",
    ]
    for row in result["top"].head(5).itertuples(index=False):
        lines.append(f"    - #{row.hashtag}: {row.count:,} in {row.tweets:,} tweets")

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 3 Hashtags.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Hashtags can contain unusual characters; make sure printing cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Imported here so the Streamlit pages can use this module without loading scikit-learn
    from src.features import load_clean_data
    from src.predict import predict_dataframe

    try:
        cleaned = load_clean_data()
        labeled = predict_dataframe(cleaned[[config.TEXT_COLUMN, config.CLEAN_TEXT_COLUMN]])
    except (FileNotFoundError, ValueError) as error:
        print(error)
        raise SystemExit(1)

    started = time.perf_counter()
    result = analyze_hashtags(labeled, top_n=config.DEFAULT_TOP_HASHTAGS)
    seconds = time.perf_counter() - started
    s = result["summary"]

    print(f"=== Hashtag analysis of {s['tweets_total']:,} tweets ({seconds:.3f} s) ===")
    print(f"Tweets with a hashtag : {s['tweets_with_hashtag']:,} ({s['share_with_hashtag_pct']}%)")
    print(f"Hashtag occurrences   : {s['total_occurrences']:,}")
    print(f"Unique hashtags       : {s['unique_hashtags']:,}")

    if result["available"]:
        print(f"\n=== Top {len(result['top'])} hashtags ===")
        print(result["top"].to_string(index=False))
        if result["by_sentiment"] is not None:
            print("\n=== Sentiment split inside the top hashtags (predicted) ===")
            print(result["by_sentiment"].to_string(index=False))
            same = (result["by_sentiment"]["total"].tolist() == result["top"]["count"].tolist())
            print(f"Stacked totals equal the hashtag counts: {'PASS' if same else 'FAIL'}")
    else:
        print(f"\n{result['message']}")

    # TC14: #A, #a and #B -> a counted twice, b once (case-insensitive)
    tc14_df = pd.DataFrame({config.TEXT_COLUMN: ["Flight #A delayed", "again #a", "nice #B"]})
    counts = count_hashtags(tc14_df).set_index("hashtag")["count"].to_dict()
    tc14 = counts == {"a": 2, "b": 1}
    print(f"\nTC14 check: {counts} -> {'PASS' if tc14 else 'FAIL'}")

    # TC15: no hashtags -> empty result and a friendly message
    tc15_result = analyze_hashtags(pd.DataFrame({config.TEXT_COLUMN: ["no tags here", "still none"]}))
    tc15 = (not tc15_result["available"]) and tc15_result["top"].empty and bool(tc15_result["message"])
    print(f"TC15 check: empty result = {tc15_result['top'].empty}, message = '{tc15_result['message']}' "
          f"-> {'PASS' if tc15 else 'FAIL'}")

    _write_notes(result, len(labeled), seconds, tc14, tc15)
    print(f"\nNotes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()