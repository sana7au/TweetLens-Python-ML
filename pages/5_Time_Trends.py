"""Time Trends page (module M17, Day 5 Hour 1).

Shows sentiment counts per day or per week for the data loaded on the Upload and Analyze
page. Only tweets with a valid date are counted; the others are ignored here and counted
in a note. Without usable dates the page shows an information message (FR-20, TC18).
All calculations are in src.trends; this page only draws.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, theme, trends

theme.init_state()
theme.page_header(
    "Time Trends",
    "Sentiment counts per day or week. Only tweets with a valid date are counted.",
)


# ---------------------------------------------------------------------------
# Chart and table
# ---------------------------------------------------------------------------
def trend_chart(table: pd.DataFrame, freq: str) -> go.Figure:
    """One line per predicted class, in the fixed sentiment colors."""
    week = freq == "week"
    fig = go.Figure()
    for label in config.CLASS_ORDER:
        when = "Week of %{x|%Y-%m-%d}" if week else "%{x|%Y-%m-%d}"
        fig.add_trace(
            go.Scatter(
                x=table["period"].tolist(),
                y=table[label].tolist(),
                mode="lines+markers",
                name=label.capitalize(),
                line={"color": theme.SENTIMENT_COLORS[label], "width": 3},
                marker={"size": 7},
                hovertemplate=f"{when}, {label}: " + "%{y:,} tweets<extra></extra>",
            )
        )
    theme.style_figure(fig, height=420)
    fig.update_layout(
        title_text=f"Sentiment per {'week' if week else 'day'}",
        legend={"orientation": "h", "y": -0.25},
    )
    fig.update_xaxes(title_text="Week starting (Monday, UTC)" if week else "Day (UTC)")
    fig.update_yaxes(title_text="Tweets", rangemode="tozero")
    return fig


def display_table(table: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Table for the 'numbers' expander with readable column names."""
    shown = table.copy()
    shown["period"] = shown["period"].dt.strftime("%Y-%m-%d")
    return shown.rename(
        columns={
            "period": "Week starting" if freq == "week" else "Day",
            "negative": "Negative",
            "neutral": "Neutral",
            "positive": "Positive",
            "total": "Total",
        }
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    if not theme.require_results():
        theme.footer_note()
        st.stop()

    results = theme.get_results()
    labeled = results["labeled"]
    source = st.session_state.get("source_name") or "the uploaded file"

    base = trends.analyze_trends(labeled, config.DEFAULT_TREND_FREQUENCY)
    if not base["available"]:
        st.info(base["message"])  # no date column or no valid date: information, not an error
        theme.footer_note()
        st.stop()

    st.caption(
        f"Trend of {base['tweets_total']:,} tweets from {source}. "
        f"Sentiment labels by {results.get('model_name', config.DEFAULT_MODEL)}."
    )

    choice = st.radio(
        "Group by",
        list(config.TREND_FREQUENCY_LABELS.values()),
        index=config.TREND_FREQUENCIES.index(config.DEFAULT_TREND_FREQUENCY),
        horizontal=True,
        key="trend_freq",
        help="Day: one point per day. Week: one point per week, weeks start on Monday.",
    )
    freq = choice.lower()
    analysis = base if freq == base["freq"] else trends.analyze_trends(labeled, freq)

    first, last = analysis["date_range"]
    cards = [
        ("Tweets with a date", f"{analysis['valid_dates']:,}", f"of {analysis['tweets_total']:,} tweets"),
        ("Ignored", f"{analysis['invalid_dates']:,}", "missing or invalid date"),
        ("First date", first, "UTC"),
        ("Last date", last, "UTC"),
    ]
    for column, (label, value, note) in zip(st.columns(4), cards):
        with column:
            st.markdown(theme.kpi_card(label, value, note), unsafe_allow_html=True)

    for note in analysis["notes"]:
        st.caption(note)

    table = analysis["table"]
    st.plotly_chart(trend_chart(table, freq), theme=None, key="trend_chart")
    unit = "week" if freq == "week" else "day"
    st.caption(
        f"Each line counts the tweets of one predicted class per {unit} ({len(table):,} {unit}s shown). "
        f"A {unit} without tweets shows 0. Positive is skin, neutral is gray, negative is brown."
    )
    if len(table) == 1:
        st.caption(f"All dates fall into a single {unit}, so each line is a single point.")

    with st.expander("Show the numbers"):
        st.dataframe(display_table(table, freq), hide_index=True)

    theme.footer_note()


main()