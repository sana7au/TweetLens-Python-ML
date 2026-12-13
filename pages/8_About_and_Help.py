"""About and Help page (module M18, Day 5 Hour 2).

Explains the CSV format (with a template download), how TweetLens works, its limitations,
the model, the team and the repository (FR-29, FR-31, NFR-13). No data is needed for this page.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config, evaluate, export, theme

theme.init_state()
theme.page_header("About and Help", "CSV format guide, limitations and project information.")

RULES = {
    "text": "Required. Non-empty text. Blank rows are removed and counted.",
    "likes": "Optional. Whole number. Invalid values become 0 and are counted.",
    "reposts": "Optional. Whole number. Invalid values become 0 and are counted.",
    "created_at": (
        "Optional. A readable date such as 2026-11-02 14:30:00. Rows with an invalid date are "
        "ignored on the Time Trends page only."
    ),
    "tweet_id": "Optional. Only shown in tables, not needed for the analysis.",
}

STAGES = [
    ("Upload", "A CSV file is read (UTF-8, or Latin-1 as a fallback) and checked. Problems give a readable message."),
    ("Clean", "Blank rows and duplicates are removed. URLs, @mentions and symbols are removed, negations such as not and never are kept."),
    ("Features", "The cleaned text becomes TF-IDF numbers with the vectorizer saved during training."),
    ("Classify", "The chosen model gives every tweet a label (positive, negative or neutral) and a confidence."),
    ("Analyze", "Hashtags are counted, likes and reposts are summarized and, with dates, a time trend is built."),
    ("Explore", "Charts, filters and tables show the results. The results can be downloaded as CSV."),
]

LIMITS = [
    "English-language tweets only. Other languages are not supported.",
    "The results describe the analyzed file only. They are not representative of all Twitter/X users.",
    "'Trending hashtags' means the most frequent hashtags in the uploaded data, not platform-wide trends.",
    "There is no live Twitter/X connection, no image analysis and no advanced sarcasm detection.",
    config.DOMAIN_NOTE,
    "The Engagement page needs a likes and/or reposts column. The Time Trends page needs a date column.",
    f"Upload limit: {config.MAX_UPLOAD_MB} MB (about 50,000 tweets). The app was tested with up to 20,000 rows.",
    "The sample file has real tweets with simulated likes, reposts and dates. Do not draw conclusions from them.",
    "Uploaded files are processed in memory and are not saved by TweetLens.",
]


def show_format_guide() -> None:
    """Accepted header names, rules and the template download."""
    st.subheader("CSV format")
    st.write(
        f"Upload a comma-separated file with a header row, up to {config.MAX_UPLOAD_MB} MB. "
        "Only the text column is required. Other columns are optional and any additional column is kept."
    )
    rows = [
        {
            "Standard column": column,
            "Required": "Yes" if column == "text" else "No",
            "Accepted header names": ", ".join(aliases),
            "Rules": RULES.get(column, ""),
        }
        for column, aliases in config.ACCEPTED_HEADERS.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Header names are not case-sensitive and spaces are ignored.")

    st.download_button(
        "Download template CSV",
        data=export.build_template_csv(),
        file_name=config.TEMPLATE_FILE_NAME,
        mime="text/csv",
        key="download_template",
        help="A small file with the expected headers and 3 example rows. Replace the examples with your tweets.",
    )
    st.caption("The template opens in Excel with the correct headers. The 3 rows are examples to replace.")


def show_how_it_works() -> None:
    st.subheader("How TweetLens works")
    for number, (title, body) in enumerate(STAGES, start=1):
        st.markdown(f"**{number}. {title}.** {body}")


def show_limits() -> None:
    st.subheader("Limitations")
    for item in LIMITS:
        st.markdown(f"- {item}")


def show_model() -> None:
    st.subheader("The model")
    st.write(
        "Every tweet is turned into TF-IDF features. Logistic Regression is the primary classifier. "
        "KNN, Decision Tree and ANN were trained on the same data for comparison and can be chosen on "
        "the Upload and Analyze page."
    )
    try:
        saved = evaluate.load_metrics()
    except (FileNotFoundError, ValueError):
        st.caption("Test results appear here after the models have been trained.")
        return
    st.caption(
        f"Logistic Regression on the unseen test set: accuracy {saved['accuracy']:.4f}, "
        f"macro-F1 {saved['macro_f1']:.4f}. Details are on the Model Performance page."
    )


def show_team() -> None:
    st.subheader("Project team")
    for label, value in config.PROJECT_INFO.items():
        st.markdown(f"**{label}:** {value}")
    st.markdown("**Group members:**")
    for name, registration in config.PROJECT_TEAM:
        st.markdown(f"- {name} ({registration})")


def show_repository() -> None:
    st.subheader("Repository")
    url = config.REPO_URL
    if url and "<" not in url:
        st.markdown(f"Source code, report and setup instructions: [{url}]({url})")
    else:
        st.caption("The repository link appears here once REPO_URL is set in src/config.py.")
    if config.LIVE_URL:
        st.markdown(f"Live version: [{config.LIVE_URL}]({config.LIVE_URL})")


def main() -> None:
    st.write(
        "TweetLens turns a CSV of tweets into a clear summary: sentiment, the most frequent hashtags and "
        "engagement. It was built as the semester project for Artificial Intelligence."
    )
    show_format_guide()
    show_how_it_works()
    show_limits()
    show_model()
    show_team()
    show_repository()
    theme.footer_note()


main()