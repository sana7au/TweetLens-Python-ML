"""Executable test-case table for TweetLens (module M19).

The 24 test cases of Section 14 of the project plan, each with its input, the expected
result and a check that runs the real code and reports the ACTUAL result.

Run `python -m src.testcases` from the project root. It runs all cases, prints one line
per case and writes:
  - the section '## Day 5 Test Cases' of docs/report_notes.md (a markdown table),
  - docs/test_case_table.csv (the same table for Excel or the report).

Statuses: PASS, FAIL, NOT RUN (a needed model or data file is missing) and PENDING
(manual case TC24 that has no recorded result yet).
TC24 (new virtual environment) is manual. After the clean-install test of Day 5 Hour 4,
record it in docs/manual_test_results.json, for example:
  {"TC24": {"status": "PASS", "actual": "Fresh venv from requirements.txt, all 9 pages opened"}}
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src import config

PASS, FAIL, NOT_RUN, PENDING = "PASS", "FAIL", "NOT RUN", "PENDING"
SECTION_TITLE = "## Day 5 Test Cases (written by python -m src.testcases)"
SECTION_END = "<!-- end test case table -->"
UI_TIMEOUT = 120


class NotRun(Exception):
    """A check cannot run because a needed file is missing."""


@dataclass(frozen=True)
class Case:
    tc: str
    area: str
    input: str
    expected: str
    module: str
    check: Callable[[], tuple[bool, str]]
    manual: bool = False


@dataclass(frozen=True)
class CaseResult:
    tc: str
    area: str
    input: str
    expected: str
    module: str
    actual: str
    status: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _need(*paths: Path) -> None:
    missing = [Path(p).name for p in paths if not Path(p).exists()]
    if missing:
        raise NotRun(
            f"Not run: missing {', '.join(missing)}. Run python -m src.train and python -m src.trends first."
        )


def _app(page: str, results: dict | None = None, source: str = "demo.csv"):
    """Open a Streamlit page in the test runner, optionally with stored analysis results."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(config.ROOT_DIR / "pages" / page), default_timeout=UI_TIMEOUT)
    if results is not None:
        app.session_state["results"] = results
        app.session_state["source_name"] = source
    return app.run()


def _kpi_values(app) -> dict:
    html = " ".join(element.value for element in app.markdown)
    return dict(re.findall(r'tl-kpi-label">([^<]+)</div><div class="tl-kpi-value">([^<]+)</div>', html))


def _demo_labeled() -> pd.DataFrame:
    """6 predicted tweets with known values: 2 negative, 2 neutral, 2 positive."""
    texts = [
        "Great flight thanks!!", "Delayed again #fail", "Where is my bag?",
        "Thanks for the help", "Worst service ever", "What gate is it?",
    ]
    return pd.DataFrame(
        {
            "tweet_id": range(1, 7),
            config.TEXT_COLUMN: texts,
            config.CLEAN_TEXT_COLUMN: [t.lower() for t in texts],
            config.SENTIMENT_COLUMN: ["positive", "negative", "neutral", "positive", "negative", "neutral"],
            config.CONFIDENCE_COLUMN: [0.9, 0.8, 0.5, 0.7, 0.95, 0.4],
        }
    )


def _results_for(labeled: pd.DataFrame) -> dict:
    return {
        "ok": True,
        "labeled": labeled,
        "summary": {"rows_out": len(labeled)},
        "model_name": config.DEFAULT_MODEL,
    }


# ---------------------------------------------------------------------------
# Checks: each returns (passed, actual result text)
# ---------------------------------------------------------------------------
def _tc01():
    from src.preprocess import clean_text

    out = clean_text("Check this https://t.co/abc @United #Delayed!!")
    return out == "check this delayed!!", f"'{out}'"


def _tc02():
    from src.preprocess import clean_text

    out = clean_text("not happy with the service")
    return "not" in out.split(), f"'{out}'"


def _tc03():
    from src.preprocess import preprocess_dataframe

    df = pd.DataFrame({"text": ["good flight", "good flight", "good flight", "bad delay"]})
    _, summary = preprocess_dataframe(df)
    ok = summary["removed_duplicates"] == 2 and summary["rows_out"] == 2
    return ok, f"removed_duplicates={summary['removed_duplicates']}, rows_out={summary['rows_out']}"


def _tc04():
    from src.preprocess import preprocess_dataframe

    df = pd.DataFrame({"text": ["good flight", "", None, "   "]})
    _, summary = preprocess_dataframe(df)
    ok = summary["removed_missing"] == 3 and summary["rows_out"] == 1
    return ok, f"removed_missing={summary['removed_missing']}, rows_out={summary['rows_out']}"


def _tc05():
    from src.validators import ValidationError, load_and_validate

    try:
        load_and_validate(b"id,comment\n1,hello\n")
    except ValidationError as error:
        message = str(error)
        ok = "No text column found" in message and all(n in message for n in config.ACCEPTED_HEADERS["text"])
        return ok, message
    return False, "no error was raised"


def _tc06():
    from src.validators import load_and_validate

    df, report = load_and_validate(b"tweet,retweets\nhello world,3\n")
    ok = "text" in df.columns and "reposts" in df.columns and report["mapped_columns"] == {
        "text": "tweet",
        "reposts": "retweets",
    }
    return ok, f"mapped_columns={report['mapped_columns']}"


def _tc07():
    from src.validators import ValidationError, load_and_validate

    try:
        load_and_validate(b"")
    except ValidationError as error:
        return "empty" in str(error).lower(), str(error)
    return False, "no error was raised"


def _tc08():
    from src.validators import load_and_validate

    df, report = load_and_validate("text\ncafé is nice\n".encode("latin-1"))
    ok = report["encoding"] == "latin-1" and df["text"].iloc[0] == "café is nice"
    return ok, f"loaded with encoding {report['encoding']}, text '{df['text'].iloc[0]}'"


def _tc09():
    from src.features import fit_vectorizer

    train = ["good flight", "good service", "bad delay", "bad service", "good trip"]
    vec = fit_vectorizer(train)
    matrix = vec.transform(["zebra good", "zebra bad"])
    ok = set(vec.vocabulary_) == {"good", "bad", "service"} and "zebra" not in vec.vocabulary_
    ok = ok and matrix.shape == (2, len(vec.vocabulary_))
    return ok, f"vocabulary {sorted(vec.vocabulary_)}; test-only word 'zebra' ignored; matrix shape {matrix.shape}"


def _tc10():
    from src import features

    if config.CLEAN_DATA_PATH.exists():
        df, source = features.load_clean_data(), "real data"
    else:
        labels = ["negative"] * 120 + ["neutral"] * 50 + ["positive"] * 30
        df, source = pd.DataFrame({config.LABEL_COLUMN: labels, config.CLEAN_TEXT_COLUMN: ["t"] * 200}), "synthetic data"
    train, test = features.make_split(df)
    _, gap = features.proportion_gap(df, train, test)
    ok = gap <= config.SPLIT_TOLERANCE_PP
    return ok, f"{source}: largest class-share gap {gap:.3f} points (limit {config.SPLIT_TOLERANCE_PP:g})"


def _tc11():
    from src import predict
    from src.features import load_split

    _need(config.VECTORIZER_PATH, config.LOGREG_PATH, config.TEST_DATA_PATH)
    _, test_df = load_split()
    out = predict.predict_dataframe(test_df[[config.TEXT_COLUMN]].head(100))
    sums = out[config.PROBABILITY_COLUMNS].sum(axis=1)
    ok = len(out) == 100 and bool(np.allclose(sums, 1.0))
    return ok, f"{len(out)} rows, probability sums between {sums.min():.6f} and {sums.max():.6f}"


def _tc12():
    from src import predict

    _need(config.VECTORIZER_PATH, config.LOGREG_PATH)
    positive = predict.predict_text("thank you so much great flight")
    negative = predict.predict_text("worst airline ever my bag is lost and flight delayed")
    ok = positive["sentiment"] == "positive" and negative["sentiment"] == "negative"
    return ok, (
        f"positive sentence -> {positive['sentiment']} ({positive['confidence']:.2f}); "
        f"negative sentence -> {negative['sentiment']} ({negative['confidence']:.2f})"
    )


def _tc13():
    from sklearn.metrics import accuracy_score, confusion_matrix

    from src.evaluate import load_metrics
    from src.features import load_split, load_vectorizer, transform_texts
    from src.train import load_model

    _need(config.METRICS_PATH, config.LOGREG_PATH, config.VECTORIZER_PATH, config.TEST_DATA_PATH)
    saved = load_metrics()
    _, test_df = load_split()
    x_test = transform_texts(load_vectorizer(), test_df[config.CLEAN_TEXT_COLUMN].astype(str))
    y_true = test_df[config.LABEL_COLUMN].astype(str).tolist()
    y_pred = load_model().predict(x_test)

    accuracy = accuracy_score(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=config.CLASS_ORDER).tolist()
    total = sum(sum(row) for row in matrix)
    ok = abs(saved["accuracy"] - accuracy) <= 1e-5 and saved["confusion_matrix"] == matrix and total == len(test_df)
    return ok, (
        f"accuracy saved {saved['accuracy']:.4f}, recomputed {accuracy:.4f}; "
        f"confusion matrix total {total:,} = test size {len(test_df):,}"
    )


def _tc14():
    from src.hashtags import count_hashtags

    df = pd.DataFrame({config.TEXT_COLUMN: ["Flight #A delayed", "again #a", "nice #B"]})
    counts = count_hashtags(df).set_index("hashtag")["count"].to_dict()
    return counts == {"a": 2, "b": 1}, str(counts)


def _tc15():
    from src.hashtags import analyze_hashtags

    result = analyze_hashtags(pd.DataFrame({config.TEXT_COLUMN: ["no tags here", "still none"]}))
    ok = (not result["available"]) and result["top"].empty and result["message"] == config.NO_HASHTAGS_MESSAGE
    return ok, f"empty result = {result['top'].empty}; message: {result['message']}"


def _tc16():
    from src.engagement import summarize_engagement

    table = summarize_engagement(pd.DataFrame({"likes": [10, 0, 5, 1], "reposts": [2, 0, 1, 1]}))
    actual = {r["metric"]: (int(r["total"]), float(r["mean"]), float(r["median"])) for r in table.to_dict("records")}
    expected = {"likes": (16, 4.0, 3.0), "reposts": (4, 1.0, 1.0), "engagement": (20, 5.0, 4.0)}
    return actual == expected, f"(total, mean, median) per metric: {actual}"


def _tc17():
    from src.engagement import analyze_engagement

    result = analyze_engagement(pd.DataFrame({config.TEXT_COLUMN: ["a", "b"]}))
    ok = (not result["available"]) and result["message"] == config.NO_ENGAGEMENT_MESSAGE and result["summary"].empty
    return ok, f"available={result['available']}; message: {result['message']}"


def _tc18():
    from src import trends

    ok, info = trends._check_tc18()
    return ok, f"day counts {info['rows']}; valid dates {info['valid']}; invalid dates ignored {info['invalid']}"


def _tc19():
    from src.trends import run_pipeline

    _need(config.VECTORIZER_PATH, config.LOGREG_PATH, config.SAMPLE_DATA_PATH)
    result = run_pipeline(config.SAMPLE_DATA_PATH)
    if not result["ok"]:
        return False, result["error"]
    result["model_name"] = config.DEFAULT_MODEL
    rows = len(result["labeled"])

    app = _app("2_Sentiment_Dashboard.py", result, config.SAMPLE_DATA_PATH.name)
    values = _kpi_values(app)
    total = sum(float(values[name].rstrip("%")) for name in ("Positive", "Neutral", "Negative"))
    ok = (not app.exception) and values.get("Tweets") == f"{rows:,}" and abs(total - 100.0) <= 0.05
    return ok, f"KPI tweets {values.get('Tweets')} (rows {rows:,}); percentages total {total:.1f}"


def _tc20():
    page = "2_Sentiment_Dashboard.py"
    results = _results_for(_demo_labeled())

    first = _app(page, results)
    first.sidebar.multiselect(key="flt_sentiments_0").set_value(["negative"]).run()
    sentiment_rows = first.dataframe[0].value if len(first.dataframe) else pd.DataFrame()
    first_values = _kpi_values(first)

    second = _app(page, results)
    second.sidebar.text_input(key="flt_keyword_0").input("thanks").run()
    keyword_rows = second.dataframe[0].value if len(second.dataframe) else pd.DataFrame()
    second_values = _kpi_values(second)

    ok = (
        not first.exception
        and not second.exception
        and first_values.get("Tweets") == "2"
        and set(sentiment_rows.get(config.SENTIMENT_COLUMN, [])) == {"negative"}
        and second_values.get("Tweets") == "2"
        and len(keyword_rows) == 2
    )
    return ok, (
        f"sentiment filter 'negative': {first_values.get('Tweets')} tweets in cards, {len(sentiment_rows)} table rows; "
        f"keyword 'thanks': {second_values.get('Tweets')} tweets in cards, {len(keyword_rows)} table rows"
    )


def _tc21():
    _need(config.VECTORIZER_PATH, config.LOGREG_PATH)
    app = _app("6_Live_Predictor.py")
    empty_ok = (not app.exception) and any(config.LIVE_EMPTY_MESSAGE in info.value for info in app.info)

    text = ("great flight " * 25)[:300]
    app.text_area(key="live_text").input(text).run()
    sentiment = _kpi_values(app).get("Sentiment")
    long_ok = (not app.exception) and sentiment in {label.capitalize() for label in config.CLASS_ORDER}
    return empty_ok and long_ok, (
        f"empty text -> asks for text: {empty_ok}; {len(text)}-character text -> prediction '{sentiment}'"
    )


def _tc22():
    from src import predict
    from src.features import load_split
    from src.trends import run_pipeline

    _need(config.VECTORIZER_PATH, config.LOGREG_PATH, config.TEST_DATA_PATH)
    _, test_df = load_split()
    base = test_df[config.TEXT_COLUMN].astype(str).tolist()
    n = config.TC22_ROWS
    created = pd.to_datetime(config.SAMPLE_START_DATE) + pd.to_timedelta(np.arange(n) * 600, unit="s")
    data = (
        pd.DataFrame(
            {
                "text": [f"{base[i % len(base)]} ref{i}" for i in range(n)],  # unique texts, so nothing is removed
                "likes": np.arange(n) % 7,
                "reposts": np.arange(n) % 3,
                "created_at": created.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        .to_csv(index=False)
        .encode("utf-8")
    )

    predict.get_vectorizer()  # the app keeps the models in memory (st.cache_resource), so load them first
    predict.get_model()
    started = time.perf_counter()
    result = run_pipeline(data)
    seconds = time.perf_counter() - started
    if not result["ok"]:
        return False, result["error"]

    summary = result["summary"]
    ok = summary["rows_in"] == n and summary["rows_out"] > 0 and seconds <= config.TC22_LIMIT_SECONDS
    return ok, (
        f"{summary['rows_out']:,} of {summary['rows_in']:,} rows analyzed in {seconds:.2f} s "
        f"(limit {config.TC22_LIMIT_SECONDS:g} s, models already loaded)"
    )


def _tc23():
    from src import export
    from src.trends import run_pipeline

    _need(config.VECTORIZER_PATH, config.LOGREG_PATH, config.SAMPLE_DATA_PATH)
    result = run_pipeline(config.SAMPLE_DATA_PATH)
    if not result["ok"]:
        return False, result["error"]
    table = pd.read_csv(io.BytesIO(export.results_csv_bytes(result["labeled"])), encoding="utf-8-sig", keep_default_na=False)
    columns = table.columns.tolist()
    ok = (
        columns[:5] == ["tweet_id", "text", "likes", "reposts", "created_at"]
        and {"sentiment", "confidence"} <= set(columns)
        and len(table) == result["summary"]["rows_out"]
    )
    return ok, f"{len(table):,} rows; columns {columns}"


def _requirements_precheck() -> str:
    path = config.ROOT_DIR / "requirements.txt"
    if not path.exists():
        return "requirements.txt is missing."
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
        return "requirements.txt is UTF-16; recreate it with: python -m pip freeze | Set-Content -Encoding ascii requirements.txt"
    lines = raw.decode("utf-8", errors="replace").splitlines()
    names = {line.split("==")[0].strip().lower() for line in lines if line.strip() and not line.startswith("#")}
    needed = ["pandas", "numpy", "scikit-learn", "joblib", "streamlit", "plotly", "matplotlib", "pytest"]
    missing = [name for name in needed if name not in names]
    return "requirements.txt lists all libraries." if not missing else f"requirements.txt is missing: {', '.join(missing)}."


def _tc24():  # manual case: only used when no manual result exists (see _manual_result)
    return False, _requirements_precheck()


CASES: list[Case] = [
    Case("TC01", "Preprocess", "Check this https://t.co/abc @United #Delayed!!",
         "No URL or mention; lower-case; the word delayed is kept", "M03", _tc01),
    Case("TC02", "Preprocess", "not happy with the service", "The word not is still present", "M03", _tc02),
    Case("TC03", "Preprocess", "File with repeated identical tweets",
         "Duplicates removed; removed count reported", "M03", _tc03),
    Case("TC04", "Preprocess", "Rows with blank or missing text", "Rows dropped; count reported", "M03", _tc04),
    Case("TC05", "Validator", "CSV with no text column",
         "Friendly error listing accepted column names", "M04", _tc05),
    Case("TC06", "Validator", "Headers named tweet and retweets", "Mapped to text and reposts", "M04", _tc06),
    Case("TC07", "Validator", "Empty CSV file", "Message that the file is empty", "M04", _tc07),
    Case("TC08", "Validator", "File saved in latin-1 encoding", "Loads without crash", "M04", _tc08),
    Case("TC09", "Features", "Fit vectorizer; inspect vocabulary",
         "Vocabulary built from training data only; test words not in training are ignored", "M05", _tc09),
    Case("TC10", "Features", "Stratified split",
         "Class proportions in train and test within 1% of full data", "M05", _tc10),
    Case("TC11", "Model", "Predict probabilities for 100 rows", "Each row's 3 probabilities sum to 1",
         "M06, M09", _tc11),
    Case("TC12", "Model", "Obviously positive and obviously negative sentences",
         "Predicted as positive and negative respectively", "M09", _tc12),
    Case("TC13", "Evaluate", "Compare metrics.json with scikit-learn recomputation",
         "Same accuracy; confusion matrix sums to test size", "M07", _tc13),
    Case("TC14", "Hashtags", "Tweets with #A, #a and #B", "a counted twice, b once (case-insensitive)", "M10", _tc14),
    Case("TC15", "Hashtags", "Tweets with no hashtags", "Empty result and a friendly message", "M10", _tc15),
    Case("TC16", "Engagement", "4 rows with known likes and reposts",
         "Totals, means and medians equal hand calculation", "M11", _tc16),
    Case("TC17", "Engagement", "File with no likes or reposts columns",
         "Information message, no error", "M11, M16", _tc17),
    Case("TC18", "Trends", "Valid and invalid dates mixed",
         "Valid dates grouped correctly; invalid ignored with a note", "M12, M17", _tc18),
    Case("TC19", "UI", "Upload sample file", "KPI counts equal row count; percentages total 100", "M15", _tc19),
    Case("TC20", "UI", "Change sentiment filter and keyword",
         "Charts and table update at once; counts correct", "M15", _tc20),
    Case("TC21", "UI", "Live Predictor with empty text and with a 300-character text",
         "Empty: asks for text. Long: returns a prediction", "M17", _tc21),
    Case("TC22", "Performance", "5,000-row CSV", "Full analysis in 10 seconds or less", "M20", _tc22),
    Case("TC23", "Export", "Download results",
         "CSV contains original columns plus sentiment and confidence", "M18", _tc23),
    Case("TC24", "Install", "New virtual environment from requirements.txt (manual test)",
         "App starts and all pages open without error", "M20, M24", _tc24, manual=True),
]


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def get_case(tc: str) -> Case:
    for case in CASES:
        if case.tc == tc:
            return case
    raise KeyError(f"Unknown test case '{tc}'.")


def _result(case: Case, actual: str, status: str) -> CaseResult:
    return CaseResult(case.tc, case.area, case.input, case.expected, case.module, actual, status)


def _manual_result(case: Case) -> CaseResult:
    """Result of a manual case from docs/manual_test_results.json, or PENDING."""
    data: object = {}
    path = Path(config.MANUAL_RESULTS_PATH)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    entry = data.get(case.tc) if isinstance(data, dict) else None
    if isinstance(entry, dict) and str(entry.get("status", "")).upper() in (PASS, FAIL):
        return _result(case, str(entry.get("actual") or "Manual result recorded."), str(entry["status"]).upper())
    return _result(case, f"Not run yet (manual test, Day 5 Hour 4). {_requirements_precheck()}", PENDING)


def run_case(case: Case) -> CaseResult:
    """Run one case. A missing file gives NOT RUN, any other exception gives FAIL (never a crash)."""
    if case.manual:
        return _manual_result(case)
    try:
        passed, actual = case.check()
        return _result(case, actual, PASS if passed else FAIL)
    except NotRun as note:
        return _result(case, str(note), NOT_RUN)
    except Exception as error:  # a crash inside a check is a failed case, not a crash of the report
        return _result(case, f"{type(error).__name__}: {error}", FAIL)


def run_all() -> list[CaseResult]:
    return [run_case(case) for case in CASES]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _cell(text: object) -> str:
    value = re.sub(r"\s+", " ", str(text)).strip().replace("|", "/")
    limit = config.TEST_CELL_MAX_CHARS
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def markdown_table(results: list[CaseResult]) -> str:
    lines = [
        "| TC | Area | Module | Input | Expected result | Actual result | Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        cells = [r.tc, r.area, r.module, r.input, r.expected, r.actual, r.status]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines)


def count_collected_tests() -> int | None:
    """Number of automated tests pytest finds (None if it cannot be counted)."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=config.ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"(\d+) tests? collected", done.stdout)
    return int(match.group(1)) if match else None


def write_outputs(
    results: list[CaseResult],
    notes_path: Path | str | None = None,
    csv_path: Path | str | None = None,
    test_count: int | None = None,
) -> None:
    """Write the table section into the report notes and the CSV copy."""
    notes_path = Path(notes_path or config.NOTES_PATH)
    csv_path = Path(csv_path or config.TESTCASE_TABLE_CSV)

    counts = Counter(r.status for r in results)
    summary = ", ".join(f"{counts[s]} {s}" for s in (PASS, FAIL, NOT_RUN, PENDING) if counts[s])
    lines = [SECTION_TITLE, f"- Test cases: {len(results)} ({summary})"]
    if test_count:
        lines.append(
            f"- Automated tests collected by pytest: {test_count:,} (python -m pytest -q must show all passed; "
            "NFR-11 asks for at least 20)"
        )
    lines += [
        "- TC24 is a manual test (clean virtual environment, Day 5 Hour 4); its result is read from "
        "docs/manual_test_results.json",
        "",
        markdown_table(results),
        SECTION_END,
    ]

    existing = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
    existing = re.sub(
        r"\n?## Day 5 Test Cases.*?" + re.escape(SECTION_END) + r"\n?", "", existing, flags=re.DOTALL
    ).rstrip()
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text((existing + "\n\n" if existing else "") + "\n".join(lines) + "\n", encoding="utf-8")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "tc": r.tc, "area": r.area, "module": r.module, "input": r.input,
                "expected": r.expected, "actual": r.actual, "status": r.status,
            }
            for r in results
        ]
    ).to_csv(csv_path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Script mode
# ---------------------------------------------------------------------------
def main() -> None:
    # Tweets contain emojis; make sure printing cannot crash a Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Running {len(CASES)} test cases (the UI cases start Streamlit's test runner, up to a minute)...\n")
    results = run_all()
    for r in results:
        print(f"{r.tc}  {r.status:<8s} {r.area:<12s} {r.actual[:105]}")

    counts = Counter(r.status for r in results)
    print("\n" + ", ".join(f"{counts[s]} {s}" for s in (PASS, FAIL, NOT_RUN, PENDING) if counts[s]))

    print("Counting the automated tests (python -m pytest --collect-only)...")
    count = count_collected_tests()
    print(f"Automated tests collected: {count if count is not None else 'could not be counted'}")

    write_outputs(results, test_count=count)
    print(f"\nSaved: {config.TESTCASE_TABLE_CSV}")
    print(f"Table written to {config.NOTES_PATH}")
    if counts[NOT_RUN]:
        print("Some cases were NOT RUN: run python -m src.train and python -m src.trends, then run this again.")
    if counts[FAIL]:
        print("Some cases FAILED. Read the 'actual' text of the failed lines above.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()