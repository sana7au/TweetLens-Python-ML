"""Project-wide constants for TweetLens. Later modules add their own entries here."""

from pathlib import Path

# Paths (resolved from this file, so they work from any working directory)
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "Tweets.csv"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "clean.csv"
NOTES_PATH = ROOT_DIR / "docs" / "report_notes.md"

# Reproducibility (NFR-06)
RANDOM_SEED = 42

# Training dataset columns (Twitter US Airline Sentiment)
TEXT_COLUMN = "text"
LABEL_COLUMN = "airline_sentiment"
CLEAN_TEXT_COLUMN = "clean_text"
HASHTAGS_COLUMN = "hashtags"