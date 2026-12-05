"""Text preprocessing for TweetLens (module M03).

Implements the 8 steps of Section 5.3 of the project plan:
  1. drop missing/blank text          5. remove the '#' sign, keep the word
  2. drop exact duplicate tweets      6. keep letters, digits, ' ! ? only
  3. extract hashtags before cleaning 7. keep negation words (no stop-word removal)
  4. lower-case, remove URLs/@mentions, decode HTML entities
  8. drop rows that become empty after cleaning

Run `python -m src.preprocess` from the project root to build data/processed/clean.csv.
"""

from __future__ import annotations

import html
import re
import sys

import pandas as pd

from src import config

# ---------------------------------------------------------------------------
# Regular expressions (compiled once)
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_MENTION_RE = re.compile(r"@\w+")
# A hashtag must contain at least one letter, so "#39" or "#1" are ignored
_HASHTAG_RE = re.compile(r"#(?=\w*[^\W\d_])(\w+)")
# After lower-casing, anything except a-z, 0-9, apostrophe, ! ? and space is noise
_NOISE_RE = re.compile(r"[^a-z0-9'!? ]+")
_SPACES_RE = re.compile(r"\s+")
# Used only to verify that negations survive cleaning
_NEGATION_RE = re.compile(r"\b(?:not|no|never|nobody|nothing|neither|nor|cannot)\b|n't\b")


# ---------------------------------------------------------------------------
# Single-text helpers
# ---------------------------------------------------------------------------
def _prepare(text: str) -> str:
    """Decode HTML entities, lower-case, unify apostrophes, drop URLs and @mentions.

    Entities are decoded first so that "&amp;" becomes "&" and "&#39;" becomes an
    apostrophe instead of looking like a hashtag.
    """
    text = html.unescape(str(text)).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    return text


def extract_hashtags(text: str) -> list[str]:
    """Return the hashtags of one tweet, lower-case and without the '#' sign."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return []
    return _HASHTAG_RE.findall(_prepare(text))


def clean_text(text: str) -> str:
    """Clean one tweet for the classifier. Negation words are kept on purpose."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return ""
    text = _prepare(text).replace("#", " ")  # keep the word, drop the sign
    text = _NOISE_RE.sub(" ", text)
    return _SPACES_RE.sub(" ", text).strip()


def has_negation(text: str) -> bool:
    """True if the (already lower-cased) text contains a negation word."""
    return bool(_NEGATION_RE.search(text))


# ---------------------------------------------------------------------------
# DataFrame pipeline (also reused later for uploaded CSV files)
# ---------------------------------------------------------------------------
def preprocess_dataframe(
    df: pd.DataFrame, text_col: str = config.TEXT_COLUMN
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run steps 1 to 8 on a table of tweets.

    Returns the cleaned table (original columns plus 'hashtags' and 'clean_text')
    and a summary dict with the counts shown in the data-quality cards:
    rows_in - removed_* = rows_out.
    """
    if text_col not in df.columns:
        raise KeyError(f"Text column '{text_col}' not found. Columns: {list(df.columns)}")

    work = df.reset_index(drop=True).copy()
    rows_in = len(work)

    # Step 1: missing or blank text
    blank = work[text_col].isna() | (work[text_col].astype(str).str.strip() == "")
    removed_missing = int(blank.sum())
    work = work.loc[~blank].copy()

    # Step 2: exact duplicate tweets (first occurrence is kept)
    duplicated = work[text_col].astype(str).str.strip().duplicated(keep="first")
    removed_duplicates = int(duplicated.sum())
    work = work.loc[~duplicated].copy()

    # Steps 3 to 7: hashtags first, then cleaning
    raw = work[text_col].astype(str)
    work[config.HASHTAGS_COLUMN] = raw.map(lambda t: " ".join(extract_hashtags(t)))
    work[config.CLEAN_TEXT_COLUMN] = raw.map(clean_text)

    # Step 8: rows with nothing left to classify
    empty = work[config.CLEAN_TEXT_COLUMN] == ""
    removed_empty = int(empty.sum())
    work = work.loc[~empty].reset_index(drop=True)

    summary = {
        "rows_in": rows_in,
        "removed_missing": removed_missing,
        "removed_duplicates": removed_duplicates,
        "removed_empty_after_cleaning": removed_empty,
        "rows_out": len(work),
    }
    return work, summary


# ---------------------------------------------------------------------------
# Script mode: build data/processed/clean.csv
# ---------------------------------------------------------------------------
def _read_csv_with_fallback(path) -> pd.DataFrame:
    """Read a CSV as utf-8, falling back to latin-1 (same rule as the upload validator)."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def _write_notes(summary: dict[str, int], neg_rows: int, neg_lost: int, examples: pd.DataFrame) -> None:
    """Write (or replace) the '## Day 1 Preprocessing' section of docs/report_notes.md."""
    lines = [
        "## Day 1 Preprocessing (written by python -m src.preprocess)",
        f"- Rows in: {summary['rows_in']:,}",
        f"- Removed, missing or blank text: {summary['removed_missing']:,}",
        f"- Removed, duplicate tweets: {summary['removed_duplicates']:,}",
        f"- Removed, empty after cleaning: {summary['removed_empty_after_cleaning']:,}",
        f"- Rows analyzed (saved to data/processed/clean.csv): {summary['rows_out']:,}",
        f"- Tweets containing a negation word: {neg_rows:,} | negations lost by cleaning: {neg_lost}",
        "- Hashtags are extracted before cleaning and stored in the 'hashtags' column",
        "",
        "### Before / after examples (random sample, seed 42)",
    ]
    for i, row in enumerate(examples.itertuples(index=False), start=1):
        before = " ".join(str(getattr(row, config.TEXT_COLUMN)).split())
        after = getattr(row, config.CLEAN_TEXT_COLUMN)
        lines.append(f"{i}. Before: {before}")
        lines.append(f"   After: {after}")

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    # Remove an older copy of this section (up to the next '## ' heading or end of file)
    existing = re.sub(r"\n?## Day 1 Preprocessing.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Tweets contain emojis; make sure printing them cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not config.RAW_DATA_PATH.exists():
        print(f"Dataset not found: {config.RAW_DATA_PATH}")
        print("Download Tweets.csv from Kaggle into data/raw first (see Day 1 Hour 2).")
        raise SystemExit(1)

    raw = _read_csv_with_fallback(config.RAW_DATA_PATH)
    clean_df, summary = preprocess_dataframe(raw)

    # Negation check: no tweet may lose its negation word during cleaning
    prepared = clean_df[config.TEXT_COLUMN].astype(str).map(_prepare)
    raw_has_neg = prepared.map(has_negation)
    clean_has_neg = clean_df[config.CLEAN_TEXT_COLUMN].map(has_negation)
    neg_rows = int(raw_has_neg.sum())
    neg_lost = int((raw_has_neg & ~clean_has_neg).sum())

    # Save only the columns later modules need
    wanted = [
        "tweet_id", config.LABEL_COLUMN, config.TEXT_COLUMN, "retweet_count",
        "tweet_created", config.HASHTAGS_COLUMN, config.CLEAN_TEXT_COLUMN,
    ]
    out = clean_df[[c for c in wanted if c in clean_df.columns]]
    config.CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.CLEAN_DATA_PATH, index=False, encoding="utf-8")

    # Re-read the saved file to prove it is valid
    saved = pd.read_csv(config.CLEAN_DATA_PATH)
    empty_saved = int(saved[config.CLEAN_TEXT_COLUMN].isna().sum())

    print("=== Preprocessing summary ===")
    for key, value in summary.items():
        print(f"{key:30s} {value:,}")
    print(f"{'check: in - removed = out':30s} "
          f"{summary['rows_in'] - summary['removed_missing'] - summary['removed_duplicates'] - summary['removed_empty_after_cleaning'] == summary['rows_out']}")
    print(f"{'tweets with a negation':30s} {neg_rows:,}")
    print(f"{'negations lost by cleaning':30s} {neg_lost}")
    print(f"{'empty clean_text in clean.csv':30s} {empty_saved}")
    print(f"Saved: {config.CLEAN_DATA_PATH}")

    examples = out.sample(n=min(6, len(out)), random_state=config.RANDOM_SEED)
    print("\n=== 6 before / after examples ===")
    for i, row in enumerate(examples.itertuples(index=False), start=1):
        print(f"{i}. BEFORE: {' '.join(str(getattr(row, config.TEXT_COLUMN)).split())}")
        print(f"   AFTER : {getattr(row, config.CLEAN_TEXT_COLUMN)}")

    _write_notes(summary, neg_rows, neg_lost, examples)
    print(f"\nNotes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()