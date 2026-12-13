"""Upload and Analyze page (module M14, Day 4 Hour 2).

Flow (Section 13 of the plan):
  1. Choose data: upload a CSV, or press 'Use sample data' (also triggered by the Home page).
  2. Validate (friendly messages, no traceback), clean, vectorize and predict, with a spinner.
  3. Show the data-quality cards and keep the results in session state for the other pages.

The processing itself is src.trends.run_pipeline (cached in theme.analyze_bytes).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src import config, export, predict, theme

theme.init_state()
theme.page_header(
    "Upload and Analyze",
    "Upload a tweet CSV or load the sample data. The text is cleaned and every tweet gets a sentiment label.",
)

NEXT_STEP_TEXT = (
    "Next step: open **Sentiment Dashboard** in the sidebar. Hashtags, Engagement and Time Trends "
    "use the same loaded data."
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def read_sample() -> bytes | None:
    """Bytes of the bundled sample file, or None (with a friendly message) if it is missing."""
    try:
        return config.SAMPLE_DATA_PATH.read_bytes()
    except OSError:
        st.error("The sample file was not found. Run `python -m src.trends` once to create it, then try again.")
        return None


def choose_model() -> str:
    """Model selector (FR-11). The choice is stored in session state under 'model_name'."""
    options = predict.available_models()
    current = st.session_state.get("model_name", config.DEFAULT_MODEL)
    if current not in options:
        current = options[0]
    choice = st.selectbox(
        "Model used for classification",
        options,
        index=options.index(current),
        key="model_picker",
        help="Logistic Regression is the primary model. KNN, Decision Tree and ANN are the comparison models.",
    )
    st.session_state["model_name"] = choice
    return choice


def select_source(uploaded, sample_clicked: bool, results, model_name: str) -> tuple[bytes, str, str, bool] | None:
    """Decide which data to analyze. Returns (bytes, name, source id, is_sample) or None."""
    if sample_clicked:
        data = read_sample()
        return None if data is None else (data, config.SAMPLE_DATA_PATH.name, "sample", True)

    if uploaded is not None:
        data = uploaded.getvalue()
        return data, uploaded.name, f"upload:{uploaded.name}:{len(data)}", False

    # The sample was loaded earlier and another model was chosen: analyze the sample again
    if results is not None and st.session_state.get("is_sample") and results.get("model_name") != model_name:
        data = read_sample()
        return None if data is None else (data, config.SAMPLE_DATA_PATH.name, "sample", True)

    return None


def analyze(data: bytes, model_name: str) -> dict[str, Any] | None:
    """Run the cached analysis with a spinner. Problems become messages, never a traceback."""
    try:
        with st.spinner("Cleaning the text, extracting features and predicting sentiment..."):
            theme.load_artifacts(model_name)
            return theme.analyze_bytes(data, model_name)
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
    except Exception:  # NFR-05: bad input must never show a traceback
        st.error(
            "Something went wrong while analyzing this file. "
            "Please check that it is a normal CSV file and try again."
        )
    return None


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
def show_results(results: dict[str, Any]) -> None:
    """Success message, data-quality cards (FR-07), notes, file details and a preview."""
    summary, report = results["summary"], results["report"]
    name = st.session_state.get("source_name") or "Uploaded file"

    st.success(
        f"Loaded `{name}`: {summary['rows_out']:,} tweets analyzed with {results['model_name']} "
        f"in {results.get('seconds', 0):.2f} s."
    )
    if st.session_state.get("is_sample"):
        st.caption("Sample file: likes, reposts and dates are simulated for demonstration.")

    st.subheader("Data quality")
    removed = (
        summary["removed_missing"] + summary["removed_duplicates"] + summary["removed_empty_after_cleaning"]
    )
    cards = [
        ("Rows in", summary["rows_in"], "tweets in the file"),
        ("Blank text", summary["removed_missing"], "rows removed"),
        ("Duplicates", summary["removed_duplicates"], "rows removed"),
        ("Empty after cleaning", summary["removed_empty_after_cleaning"], "rows removed"),
        ("Rows analyzed", summary["rows_out"], "tweets classified"),
    ]
    for column, (label, value, note) in zip(st.columns(5), cards):
        with column:
            st.markdown(theme.kpi_card(label, f"{value:,}", note), unsafe_allow_html=True)
    st.caption(f"{summary['rows_in']:,} in - {removed:,} removed = {summary['rows_in'] - removed:,} analyzed")

    messages = report.get("messages", [])
    if messages:
        st.info("\n".join(f"- {message}" for message in messages))

    with st.expander("File details"):
        st.write(
            f"Encoding: {report.get('encoding', 'unknown')} | "
            f"size: {report.get('size_bytes', 0) / 1024:,.1f} KB"
        )
        mapping = report.get("mapped_columns", {})
        st.dataframe(
            pd.DataFrame({"Standard column": list(mapping), "Column in your file": list(mapping.values())}),
            hide_index=True,
        )
        st.write(
            f"Invalid likes set to 0: {report.get('invalid_likes', 0)} | "
            f"invalid reposts set to 0: {report.get('invalid_reposts', 0)} | "
            f"rows with a missing or invalid date: {report.get('invalid_dates', 0)}"
        )

    st.subheader("Preview")
    labeled = results["labeled"]
    columns = [c for c in (config.TEXT_COLUMN, config.SENTIMENT_COLUMN, config.CONFIDENCE_COLUMN) if c in labeled.columns]
    preview = labeled[columns].head(10).copy()
    if config.CONFIDENCE_COLUMN in preview.columns:
        preview[config.CONFIDENCE_COLUMN] = preview[config.CONFIDENCE_COLUMN].round(3)
    st.dataframe(preview, hide_index=True)
    
    st.download_button(
        "Download results as CSV",
        data=export.results_csv_bytes(labeled),
        file_name=export.results_filename(name),
        mime="text/csv",
        key="download_results",
        help="All analyzed tweets with the original columns plus sentiment, confidence and probabilities.",
    )
    st.caption("The file has one row per analyzed tweet. Rows removed as blank or duplicate are not included.")

    st.info(NEXT_STEP_TEXT)
    if st.button("Clear loaded data", key="clear_results"):
        theme.clear_results()
        st.session_state["uploader_key"] += 1
        st.rerun()


def show_format_guide() -> None:
    """Short description of the accepted CSV format (full guide: About and Help page)."""
    with st.expander("Accepted CSV format"):
        st.write(
            f"A comma-separated file with a header row, up to {config.MAX_UPLOAD_MB} MB. "
            "Only the text column is required. Other columns are optional, and any other column is kept."
        )
        rows = [
            {
                "Standard column": column,
                "Required": "Yes" if column == "text" else "No",
                "Accepted header names": ", ".join(aliases),
            }
            for column, aliases in config.ACCEPTED_HEADERS.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    if not theme.models_ready():
        st.error(
            "The trained model files were not found. Run `python -m src.train` once in the project "
            "folder, then reload this page."
        )
        theme.footer_note()
        st.stop()

    model_name = choose_model()

    st.subheader("Choose your data")
    left, right = st.columns([3, 2])
    with left:
        uploaded = st.file_uploader(
            "Tweet CSV file",
            type=["csv"],
            key=f"uploader_{st.session_state['uploader_key']}",
            help=f"The file needs a text column. Limit: {config.MAX_UPLOAD_MB} MB.",
        )
    with right:
        st.write("Or try the bundled sample")
        sample_clicked = st.button(
            "Use sample data",
            key="use_sample",
            type="primary",
            help="Analyzes the bundled sample file without any upload.",
        )
        st.caption(f"{config.SAMPLE_ROWS} tweets. Likes, reposts and dates are simulated.")

    # The Home page quick-start button asks for the sample through session state
    if st.session_state.get("load_sample_requested"):
        sample_clicked = True
    st.session_state["load_sample_requested"] = False

    results = theme.get_results()
    source = select_source(uploaded, sample_clicked, results, model_name)

    if source is not None:
        data, name, source_id, is_sample = source
        needs_run = (
            sample_clicked
            or source_id != st.session_state.get("source_id")
            or (results is not None and results.get("model_name") != model_name)
        )
        if needs_run:
            outcome = analyze(data, model_name)
            if outcome is not None:
                if not outcome["ok"]:
                    st.error(outcome["error"])
                    if results is not None:
                        st.caption("The data that was loaded before stays available on the other pages.")
                elif outcome["summary"]["rows_out"] == 0:
                    st.error(
                        "No tweets are left to analyze after cleaning. "
                        "The text column may contain only links or @mentions."
                    )
                else:
                    theme.set_results(
                        {**outcome, "model_name": model_name},
                        name,
                        is_sample=is_sample,
                        source_id=source_id,
                    )
                    if is_sample:
                        st.session_state["uploader_key"] += 1  # empties the uploader
                    st.rerun()  # refreshes the sidebar status and shows the stored results
    elif results is not None and results.get("model_name") != model_name:
        st.info(
            f"The loaded data was analyzed with {results['model_name']}. "
            f"Upload the file again to analyze it with {model_name}."
        )

    results = theme.get_results()
    if results is None:
        st.info("No data loaded yet. Upload a CSV file or press **Use sample data**.")
    else:
        show_results(results)

    show_format_guide()
    theme.footer_note()


main()