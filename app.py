"""TweetLens: Twitter Trend Analyzer (Streamlit entry point and Home page).

Run from the project root with:  streamlit run app.py
"""

import streamlit as st

from src import config, theme


def home() -> None:
    """Home page: project introduction, 3-step guide and quick-start buttons."""
    theme.page_header(config.APP_TITLE, config.APP_SUBTITLE)

    st.write(
        "TweetLens turns a CSV of tweets into a clear summary. It cleans the text, classifies "
        "every tweet as positive, negative or neutral with a Logistic Regression model trained "
        "on TF-IDF features, and shows sentiment, the most frequent hashtags and engagement "
        "(likes and reposts) in an interactive dashboard."
    )

    st.subheader("How it works")
    steps = [
        (
            "Upload",
            "Upload a tweet CSV that has a text column, or load the bundled sample file with one click.",
        ),
        (
            "Analyze",
            "The text is cleaned and every tweet gets a sentiment label and a confidence score.",
        ),
        (
            "Explore",
            "Open the dashboard, hashtags, engagement and time trend pages, filter the results "
            "and download them as CSV.",
        ),
    ]
    for number, (column, (title, body)) in enumerate(zip(st.columns(3), steps), start=1):
        with column:
            st.markdown(theme.step_card(number, title, body), unsafe_allow_html=True)

    st.subheader("Quick start")
    ready = theme.models_ready()
    if not ready:
        st.warning(
            "The trained model files were not found. Run `python -m src.train` once, "
            "then reload this page."
        )

    left, middle, _ = st.columns([1, 1, 2])
    with left:
        if st.button(
            "Load sample data",
            type="primary",
            disabled=not ready,
            help="Opens Upload and Analyze and analyzes the bundled sample file.",
        ):
            theme.request_sample_load()
            st.switch_page(theme.UPLOAD_PAGE)
    with middle:
        st.page_link(theme.UPLOAD_PAGE, label="Upload your own CSV", icon=":material/upload_file:")

    st.caption(
        "The sample file has 300 tweets from the test split. Its likes, reposts and dates "
        "are simulated for demonstration."
    )
    theme.footer_note()


def main() -> None:
    theme.configure_app()  # must be the first Streamlit call of the app

    pages = [st.Page(home, title="Home", icon=theme.HOME_ICON, default=True)]
    pages += [st.Page(path, title=title, icon=icon) for path, title, icon in theme.PAGES]

    navigation = st.navigation(pages)
    theme.sidebar_status()
    navigation.run()


main()