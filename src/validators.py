"""Upload validation for TweetLens (module M04).

Turns an uploaded CSV (bytes, file path or file-like object such as a Streamlit
upload) into a table with standard column names, or raises ValidationError with a
friendly message. The UI shows that message directly, so no traceback reaches
the user (FR-30, NFR-05).

Standard columns after validation:
  text (required), likes, reposts, created_at, tweet_id (all optional).
Other columns of the file are kept unchanged.

Blank text and duplicates are NOT removed here. That is done by
src.preprocess.preprocess_dataframe, which also reports the counts.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src import config


class ValidationError(Exception):
    """Raised for any problem with an uploaded file. The message is user-friendly."""


# ---------------------------------------------------------------------------
# Step 1: get bytes and decode them
# ---------------------------------------------------------------------------
def _to_bytes(source: Any) -> bytes:
    """Return the raw bytes of a path, bytes object or file-like object."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise ValidationError(f"File not found: {path.name}")
        return path.read_bytes()
    if hasattr(source, "getvalue"):  # Streamlit UploadedFile, io.BytesIO
        data = source.getvalue()
    elif hasattr(source, "read"):
        data = source.read()
    else:
        raise ValidationError("Unsupported upload type. Please upload a CSV file.")
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def read_uploaded_csv(source: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a CSV with the encoding fallback utf-8 then latin-1.

    Returns the raw table and a dict with 'encoding' and 'size_bytes'.
    """
    raw = _to_bytes(source)
    size = len(raw)

    if size > config.MAX_UPLOAD_BYTES:
        raise ValidationError(
            f"The file is {size / 1024 / 1024:.1f} MB. The limit is "
            f"{config.MAX_UPLOAD_MB} MB. Please upload a smaller file."
        )
    if not raw.strip():
        raise ValidationError("The file is empty. Please upload a CSV that contains tweets.")

    try:
        text = raw.decode("utf-8-sig")  # also removes an Excel BOM
        encoding = "utf-8"
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # latin-1 can decode any byte sequence
        encoding = "latin-1"

    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError:  # must come before ValueError (it is a subclass)
        raise ValidationError("The file is empty. Please upload a CSV that contains tweets.") from None
    except (pd.errors.ParserError, ValueError):
        raise ValidationError(
            "The file could not be read as a CSV. Please check that it is a comma-separated "
            "file with a header row."
        ) from None

    return df, {"encoding": encoding, "size_bytes": size}


# ---------------------------------------------------------------------------
# Step 2: map header aliases to standard names
# ---------------------------------------------------------------------------
def _normalise_header(name: Any) -> str:
    """Lower-case, trim and replace spaces by underscores ('Full Text ' -> 'full_text')."""
    return re.sub(r"\s+", "_", str(name).strip().lower())


def map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename accepted header aliases to the standard names.

    Returns the renamed table and a dict {standard name: header found in the file}.
    """
    work = df.copy()
    work.columns = [_normalise_header(c) for c in work.columns]
    work = work.loc[:, ~work.columns.duplicated()]  # keep the first of repeated headers

    mapping: dict[str, str] = {}
    rename: dict[str, str] = {}
    for canonical, aliases in config.ACCEPTED_HEADERS.items():
        for alias in aliases:
            if alias in work.columns:
                mapping[canonical] = alias
                if alias != canonical:
                    rename[alias] = canonical
                break
    return work.rename(columns=rename), mapping


# ---------------------------------------------------------------------------
# Step 3: clean the optional columns
# ---------------------------------------------------------------------------
def _clean_count_column(series: pd.Series) -> tuple[pd.Series, int]:
    """Whole non-negative numbers stay; anything else becomes 0 and is counted."""
    numeric = pd.to_numeric(series, errors="coerce")
    bad = numeric.isna() | (numeric < 0) | ((numeric % 1) != 0)
    cleaned = numeric.where(~bad, 0).astype("int64")
    return cleaned, int(bad.sum())


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates to UTC timestamps; unparsable or missing values become NaT."""
    try:
        return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce", utc=True)


# ---------------------------------------------------------------------------
# Step 4: full validation
# ---------------------------------------------------------------------------
def validate_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate a raw table. Returns (standardised table, report)."""
    if df.shape[1] == 0:
        raise ValidationError("The file is empty. Please upload a CSV that contains tweets.")
    if len(df) == 0:
        raise ValidationError("The file has headers but no rows. Please upload a CSV with tweets.")

    work, mapping = map_columns(df)

    if "text" not in mapping:
        accepted = ", ".join(config.ACCEPTED_HEADERS["text"])
        found = ", ".join(str(c) for c in list(work.columns)[:15]) or "none"
        raise ValidationError(
            f"No text column found. The file needs a column named one of: {accepted}. "
            f"Columns found in your file: {found}."
        )

    all_blank = (work["text"].isna() | work["text"].astype(str).str.strip().eq("")).all()
    if all_blank:
        raise ValidationError("The text column has no usable tweets (every row is blank).")

    report: dict[str, Any] = {
        "rows_in": len(work),
        "mapped_columns": mapping,
        "has_likes": "likes" in work.columns,
        "has_reposts": "reposts" in work.columns,
        "has_dates": "created_at" in work.columns,
        "invalid_likes": 0,
        "invalid_reposts": 0,
        "valid_dates": 0,
        "invalid_dates": 0,
        "messages": [],
    }
    messages: list[str] = report["messages"]

    if report["has_likes"]:
        work["likes"], report["invalid_likes"] = _clean_count_column(work["likes"])
        if report["invalid_likes"]:
            messages.append(f"{report['invalid_likes']} invalid likes values were set to 0.")
    else:
        messages.append("No likes column found. Likes will be skipped on the Engagement page.")

    if report["has_reposts"]:
        work["reposts"], report["invalid_reposts"] = _clean_count_column(work["reposts"])
        if report["invalid_reposts"]:
            messages.append(f"{report['invalid_reposts']} invalid reposts values were set to 0.")
    else:
        messages.append("No reposts column found. Reposts will be skipped on the Engagement page.")

    if report["has_dates"]:
        work["created_at"] = _parse_dates(work["created_at"])
        report["valid_dates"] = int(work["created_at"].notna().sum())
        report["invalid_dates"] = len(work) - report["valid_dates"]
        if report["invalid_dates"]:
            messages.append(
                f"{report['invalid_dates']} rows have a missing or invalid date. "
                "They are ignored by the Time Trends page only."
            )
    else:
        messages.append("No date column found. The Time Trends page will be skipped.")

    return work, report


def load_and_validate(source: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read an upload and validate it. This is the function the UI calls."""
    df, info = read_uploaded_csv(source)
    work, report = validate_dataframe(df)
    report.update(info)
    return work, report