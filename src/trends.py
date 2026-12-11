"""Time trends, sample data and edge-case files for TweetLens (module M12).

What this module does (Section 13, Day 3 Hour 4 of the plan):
  1. sentiment_over_time / analyze_trends: sentiment counts per day or per week, using
     only rows with a valid timestamp. Rows with a missing or invalid date are ignored
     and counted (TC18). Without usable dates the result is 'not available' with a
     friendly message, never an error (FR-20).
  2. build_sample_data / write_sample_data: data/sample/sample_tweets.csv, 300 tweets
     from the TEST split plus SIMULATED likes, reposts and dates (FR-02).
  3. write_edge_files: four edge-case CSVs in tests/data (empty, no text column,
     no engagement columns, invalid dates).
  4. run_pipeline: validate -> preprocess -> predict -> hashtags, engagement and
     trends for one file. The Upload page on Day 4 follows the same order.

All dates are converted to UTC, so a tweet written at 23:30 in UTC-8 is counted on
the next UTC day. Weeks start on Monday.

Run `python -m src.trends` from the project root. It writes the sample and edge files,
checks TC18, runs the sample file and the four edge files through the whole pipeline.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config


# ---------------------------------------------------------------------------
# Time trends
# ---------------------------------------------------------------------------
def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse dates to UTC timestamps; missing or unparsable values become NaT."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    try:
        return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):  # older pandas without format="mixed"
        return pd.to_datetime(series, errors="coerce", utc=True)


def _check_frequency(freq: str) -> str:
    freq = str(freq).strip().lower()
    if freq not in config.TREND_FREQUENCIES:
        raise ValueError(f"Unknown frequency '{freq}'. Choose one of: {', '.join(config.TREND_FREQUENCIES)}.")
    return freq


def _period_start(stamps: pd.Series, freq: str) -> pd.Series:
    """Start of the day (UTC), or of the week (Monday), as a naive timestamp."""
    days = stamps.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    if freq == "week":
        days = days - pd.to_timedelta(days.dt.day_of_week, unit="D")
    return days


def sentiment_over_time(
    df: pd.DataFrame,
    freq: str = config.DEFAULT_TREND_FREQUENCY,
    sentiment_column: str = config.SENTIMENT_COLUMN,
) -> pd.DataFrame:
    """Sentiment counts per day or week. Columns: period, negative, neutral, positive, total.

    Only rows with a valid date are counted. Periods without tweets between the first
    and the last date are listed with zeros, so the line chart has no gaps.
    An empty table (same columns) is returned when no row has a valid date.
    """
    freq = _check_frequency(freq)
    for column in (config.CREATED_AT_COLUMN, sentiment_column):
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found. Columns: {list(df.columns)}")

    work = df.reset_index(drop=True)
    stamps = parse_timestamps(work[config.CREATED_AT_COLUMN])
    valid = stamps.notna()
    if not valid.any():
        return pd.DataFrame(columns=config.TREND_COLUMNS)

    periods = _period_start(stamps[valid], freq)
    labels = work.loc[valid, sentiment_column].astype(str)

    counts = pd.crosstab(periods, labels).reindex(columns=config.CLASS_ORDER, fill_value=0)
    full_range = pd.date_range(counts.index.min(), counts.index.max(), freq="D" if freq == "day" else "7D")
    counts = counts.reindex(full_range, fill_value=0).astype("int64")
    counts["total"] = counts[config.CLASS_ORDER].sum(axis=1)

    counts.columns.name = None
    return counts.rename_axis("period").reset_index()


def analyze_trends(df: pd.DataFrame, freq: str = config.DEFAULT_TREND_FREQUENCY) -> dict[str, Any]:
    """Everything the Time Trends page needs in one call.

    Returns a dict with:
      available      False without a date column or without any valid date (FR-20)
      message        friendly text for the page when available is False, else ''
      notes          information lines (rows ignored because of their date, UTC note)
      freq           'day' or 'week'
      tweets_total   number of rows analyzed
      valid_dates    rows with a usable date
      invalid_dates  rows with a missing or invalid date (ignored here only)
      date_range     (first date, last date) as 'YYYY-MM-DD' text, or None
      table          period, negative, neutral, positive, total
    """
    freq = _check_frequency(freq)
    result: dict[str, Any] = {
        "available": False,
        "message": "",
        "notes": [],
        "freq": freq,
        "tweets_total": len(df),
        "valid_dates": 0,
        "invalid_dates": 0,
        "date_range": None,
        "table": pd.DataFrame(columns=config.TREND_COLUMNS),
    }

    if config.CREATED_AT_COLUMN not in df.columns:
        result["message"] = config.NO_TIMESTAMPS_MESSAGE
        return result

    stamps = parse_timestamps(df[config.CREATED_AT_COLUMN])
    valid = int(stamps.notna().sum())
    result["valid_dates"] = valid
    result["invalid_dates"] = len(df) - valid

    if valid == 0:
        result["message"] = config.NO_VALID_DATES_MESSAGE
        return result

    table = sentiment_over_time(df, freq)  # raises KeyError if the sentiment column is missing
    notes: list[str] = []
    if result["invalid_dates"]:
        notes.append(
            f"{result['invalid_dates']} rows have a missing or invalid date and are ignored on this page."
        )
    notes.append("Dates are shown in UTC; weeks start on Monday.")

    result.update(
        available=True,
        notes=notes,
        table=table,
        date_range=(f"{stamps.min():%Y-%m-%d}", f"{stamps.max():%Y-%m-%d}"),
    )
    return result


# ---------------------------------------------------------------------------
# Sample data (SIMULATED likes, reposts and dates)
# ---------------------------------------------------------------------------
def build_sample_data(
    test_df: pd.DataFrame,
    rows: int = config.SAMPLE_ROWS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Sample tweets from the TEST split plus simulated likes, reposts and dates.

    Columns: tweet_id, text (original tweet), likes, reposts, created_at.
    The tweets are real dataset tweets; likes, reposts and dates are random numbers
    made with a fixed seed, so the file is the same every time. The true sentiment
    label is left out on purpose: the app must predict it.
    """
    n = min(int(rows), len(test_df))
    chosen = test_df.sample(n=n, random_state=seed).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    likes = np.minimum(rng.geometric(0.3, size=n) - 1, 200)   # many zeros, a few high values
    reposts = rng.binomial(likes, 0.3)                        # never more than likes
    seconds = rng.integers(0, config.SAMPLE_DAYS * 24 * 3600, size=n)
    created = pd.Timestamp(config.SAMPLE_START_DATE) + pd.to_timedelta(seconds, unit="s")

    sample = pd.DataFrame(
        {
            "tweet_id": chosen["tweet_id"] if "tweet_id" in chosen.columns else range(1, n + 1),
            config.TEXT_COLUMN: chosen[config.TEXT_COLUMN],
            "likes": likes.astype("int64"),
            "reposts": reposts.astype("int64"),
            config.CREATED_AT_COLUMN: created.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    return sample.sort_values(config.CREATED_AT_COLUMN).reset_index(drop=True)


SAMPLE_NOTE = """# Sample data note

`sample_tweets.csv` is a demo file for TweetLens.

- **tweet_id and text:** {rows} real tweets taken from the TEST split of the Twitter US Airline
  Sentiment dataset (Crowdflower, via Kaggle). The dataset license is noted in the project report.
- **likes, reposts and created_at are SIMULATED.** The airline dataset has no likes column and its
  dates cover only one week, so these three columns were generated with random numbers (seed {seed})
  to demonstrate the Engagement and Time Trends pages. They are not real engagement data and must not
  be used for conclusions. Simulated dates run from {start} for {days} days.
- The true sentiment label is not included. The app predicts it.
- Rebuild the file with: `python -m src.trends`
"""


def write_sample_data(
    sample: pd.DataFrame,
    path: Path | str = config.SAMPLE_DATA_PATH,
    note_path: Path | str | None = config.SAMPLE_NOTE_PATH,
) -> Path:
    """Write the sample CSV (UTF-8 with BOM, so Excel shows emojis and accents correctly)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    if note_path is not None:
        note = SAMPLE_NOTE.format(
            rows=len(sample), seed=config.RANDOM_SEED, start=config.SAMPLE_START_DATE, days=config.SAMPLE_DAYS
        )
        Path(note_path).write_text(note, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Edge-case files
# ---------------------------------------------------------------------------
EDGE_FILE_CONTENTS: dict[str, bytes] = {
    # 1. completely empty file
    "edge_empty.csv": b"",
    # 2. no text column (none of: text, tweet, content, full_text)
    "edge_no_text_column.csv": (
        b"id,comment,likes\n"
        b"1,great flight,3\n"
        b"2,late again,0\n"
    ),
    # 3. no likes or reposts columns, but valid dates
    "edge_no_engagement.csv": (
        b"text,created_at\n"
        b"Great crew and smooth flight #happy,2026-11-02 09:15:00\n"
        b"Delayed again and very annoyed #delayed,2026-11-02 18:40:00\n"
        b"Where is my luggage,2026-11-03 08:05:00\n"
        b"Thanks for the quick help,2026-11-03 12:30:00\n"
        b"Cancelled flight and no refund #fail,2026-11-03 20:10:00\n"
        b"What gate is flight 12 boarding at,2026-11-04 07:45:00\n"
        b"Worst service ever #fail,2026-11-04 15:20:00\n"
        b"Loved the new seats,2026-11-04 21:00:00\n"
    ),
    # 4. five valid dates, three invalid dates (text, empty, impossible), one invalid reposts value
    "edge_invalid_dates.csv": (
        b"text,likes,reposts,created_at\n"
        b"Great crew and smooth flight #happy,5,1,2026-11-02 09:15:00\n"
        b"Delayed again and very annoyed #delayed,0,0,2026-11-02 18:40:00\n"
        b"Where is my luggage,2,0,not a date\n"
        b"Thanks for the quick help,8,2,2026-11-03 12:05:00\n"
        b"Cancelled flight and no refund,1,abc,2026-11-04 07:30:00\n"
        b"What gate is flight 12 boarding at,0,0,\n"
        b"Worst service ever #fail,3,1,2026-13-45\n"
        b"Loved the new seats,6,0,2026-11-04 21:10:00\n"
    ),
}


def write_edge_files(directory: Path | str = config.EDGE_DATA_DIR) -> list[Path]:
    """Write the four edge-case CSV files (bytes are written as they are, no line-ending changes)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in EDGE_FILE_CONTENTS.items():
        path = directory / name
        path.write_bytes(content)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Whole pipeline for one file
# ---------------------------------------------------------------------------
def run_pipeline(
    source: Any,
    freq: str = config.DEFAULT_TREND_FREQUENCY,
    model_name: str = config.DEFAULT_MODEL,
) -> dict[str, Any]:
    """Validate -> preprocess -> predict -> hashtags, engagement and trends for one file.

    A bad file gives {'ok': False, 'error': friendly message} instead of an exception.
    """
    # Imported here so this module can be used without loading scikit-learn
    from src.engagement import analyze_engagement
    from src.hashtags import analyze_hashtags
    from src.predict import predict_dataframe
    from src.preprocess import preprocess_dataframe
    from src.validators import ValidationError, load_and_validate

    try:
        validated, report = load_and_validate(source)
    except ValidationError as error:
        return {"ok": False, "error": str(error)}

    cleaned, summary = preprocess_dataframe(validated)
    labeled = predict_dataframe(cleaned, model_name)
    return {
        "ok": True,
        "report": report,
        "summary": summary,
        "labeled": labeled,
        "hashtags": analyze_hashtags(labeled),
        "engagement": analyze_engagement(labeled),
        "trends": analyze_trends(labeled, freq),
    }


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def _check_tc18() -> tuple[bool, dict[str, Any]]:
    """TC18: valid and invalid dates mixed; valid dates are grouped correctly, invalid ignored."""
    table = pd.DataFrame(
        {
            config.CREATED_AT_COLUMN: [
                "2026-11-02 08:00:00", "2026-11-02 20:00:00", "2026-11-03 10:00:00",
                "not a date", None, "2026-11-02 12:00:00",
            ],
            config.SENTIMENT_COLUMN: ["negative", "positive", "neutral", "negative", "positive", "negative"],
        }
    )
    result = analyze_trends(table, "day")
    rows = [
        (f"{r['period']:%Y-%m-%d}", r["negative"], r["neutral"], r["positive"], r["total"])
        for r in result["table"].to_dict("records")
    ]
    expected = [("2026-11-02", 2, 0, 1, 3), ("2026-11-03", 0, 1, 0, 1)]
    ok = (
        rows == expected
        and result["valid_dates"] == 4
        and result["invalid_dates"] == 2
        and any("2 rows" in note for note in result["notes"])
    )
    return ok, {"rows": rows, "valid": result["valid_dates"], "invalid": result["invalid_dates"]}


def _write_notes(info: dict[str, Any]) -> None:
    """Write (or replace) the '## Day 3 Trends and Sample Data' section of docs/report_notes.md."""
    lines = [
        "## Day 3 Trends and Sample Data (written by python -m src.trends)",
        "- Trends: sentiment counts per day or per week (weeks start Monday), dates converted to UTC, "
        "only valid timestamps counted; empty periods are shown as zero",
        "- Rows with a missing or invalid date are ignored on the Trends page only and reported in a note (TC18)",
        "- No date column or no valid date gives an information message, not an error",
        f"- TC18 (valid and invalid dates mixed): {'PASS' if info['tc18'] else 'FAIL'}",
        f"- Sample file: data/sample/sample_tweets.csv, {info['sample_rows']} tweets from the test split; "
        f"likes, reposts and dates are SIMULATED (seed {config.RANDOM_SEED}, dates from {config.SAMPLE_START_DATE} "
        f"for {config.SAMPLE_DAYS} days); true sentiment label not included",
        f"- Sample file through the whole pipeline in {info['seconds']:.2f} s: "
        f"{info['summary']['rows_out']:,} of {info['summary']['rows_in']:,} rows analyzed, "
        f"{info['valid_dates']} valid dates, trends days {info['days']}",
        f"- Edge files (tests/data): {'all 4 run without a crash' if info['edge_ok'] else 'SOME FAILED'}",
    ]
    for name, detail in info["edge"]:
        lines.append(f"  - {name}: {detail}")

    existing = config.NOTES_PATH.read_text(encoding="utf-8") if config.NOTES_PATH.exists() else ""
    existing = re.sub(r"\n?## Day 3 Trends and Sample Data.*?(?=\n## |\Z)", "", existing, flags=re.DOTALL).rstrip()
    config.NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.NOTES_PATH.write_text(existing + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Tweets contain emojis; make sure printing cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from src.features import load_split

    try:
        _, test_df = load_split()
    except FileNotFoundError as error:
        print(error)
        raise SystemExit(1)

    # --- 1. Sample file and edge files -------------------------------------
    sample = build_sample_data(test_df)
    write_sample_data(sample)
    edge_paths = write_edge_files()
    print(f"Saved: {config.SAMPLE_DATA_PATH} ({len(sample)} rows, simulated likes, reposts and dates)")
    print(f"Saved: {config.SAMPLE_NOTE_PATH}")
    for path in edge_paths:
        print(f"Saved: {path}")

    # --- 2. TC18 -----------------------------------------------------------
    tc18, tc18_info = _check_tc18()
    print(f"\nTC18 check: day counts {tc18_info['rows']}, valid dates {tc18_info['valid']}, "
          f"invalid dates {tc18_info['invalid']} -> {'PASS' if tc18 else 'FAIL'}")

    # --- 3. Sample file through the whole pipeline -------------------------
    try:
        started = time.perf_counter()
        result = run_pipeline(config.SAMPLE_DATA_PATH)
        seconds = time.perf_counter() - started
    except (FileNotFoundError, ValueError) as error:
        print(error)
        print("Run python -m src.train first if the models are missing.")
        raise SystemExit(1)

    if not result["ok"]:
        print(f"The sample file was rejected: {result['error']}")
        raise SystemExit(1)

    trends, week = result["trends"], analyze_trends(result["labeled"], "week")
    print(f"\n=== Sample file through validate, preprocess, predict and analysis ({seconds:.2f} s) ===")
    print(f"Rows analyzed: {result['summary']['rows_out']} of {result['summary']['rows_in']}")
    print(f"Hashtags available: {result['hashtags']['available']} | "
          f"engagement metrics: {result['engagement']['metric_options']} | trends available: {trends['available']}")
    print(f"Date range: {trends['date_range'][0]} to {trends['date_range'][1]}")
    print("\nSentiment per day (first 7 days):")
    print(trends["table"].head(7).to_string(index=False))
    print("\nSentiment per week:")
    print(week["table"].to_string(index=False))
    weekly_total = int(week["table"]["total"].sum())
    print(f"Weekly total = {weekly_total} (must equal valid dates {week['valid_dates']}) "
          f"-> {'PASS' if weekly_total == week['valid_dates'] else 'FAIL'}")

    # --- 4. Edge files through the whole pipeline --------------------------
    expectations = {
        "edge_empty.csv": lambda r: not r["ok"],
        "edge_no_text_column.csv": lambda r: not r["ok"],
        "edge_no_engagement.csv": lambda r: r["ok"] and not r["engagement"]["available"] and r["trends"]["available"],
        "edge_invalid_dates.csv": lambda r: r["ok"] and r["trends"]["available"] and r["trends"]["invalid_dates"] == 3,
    }
    print("\n=== Edge files ===")
    edge: list[tuple[str, str]] = []
    edge_ok = True
    for path in edge_paths:
        try:
            outcome = run_pipeline(path)
            if outcome["ok"]:
                detail = (f"processed, {outcome['summary']['rows_out']} rows, "
                          f"engagement available = {outcome['engagement']['available']}, "
                          f"valid dates {outcome['trends']['valid_dates']}, invalid dates {outcome['trends']['invalid_dates']}")
            else:
                detail = f"friendly message: {outcome['error']}"
            passed = bool(expectations[path.name](outcome))
        except Exception as error:  # a crash is exactly what this check looks for
            detail, passed = f"CRASH {type(error).__name__}: {error}", False
        edge_ok = edge_ok and passed
        edge.append((path.name, detail))
        print(f"{'PASS' if passed else 'FAIL'}  {path.name}: {detail}")
    print(f"\nAll 4 edge files run without a crash: {'PASS' if edge_ok else 'FAIL'}")

    _write_notes(
        {
            "tc18": tc18,
            "sample_rows": len(sample),
            "seconds": seconds,
            "summary": result["summary"],
            "valid_dates": trends["valid_dates"],
            "days": len(trends["table"]),
            "edge": edge,
            "edge_ok": edge_ok,
        }
    )
    print(f"Notes written to {config.NOTES_PATH}")


if __name__ == "__main__":
    main()