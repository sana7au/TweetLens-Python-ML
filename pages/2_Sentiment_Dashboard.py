"""Sentiment Dashboard page (module M15, Day 4 Hour 3).

Shows, for the data loaded on the Upload and Analyze page:
  KPI cards (total, % positive, neutral, negative), a donut chart, a confidence
  histogram and a searchable tweet table.
The sidebar filters (sentiment, confidence range, keyword) update every view at once.
All calculations are in src.dashboard; this page only draws.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, dashboard, export, theme

theme.init_state()
st.session_state.setdefault("filter_version", 0)  # changing it recreates the filter widgets (reset)

theme.page_header(
    "Sentiment Dashboard",
    "Sentiment overview, filters and a searchable tweet table. Filters are in the sidebar.",
)


# ---------------------------------------------------------------------------
# Filters (sidebar)
# ---------------------------------------------------------------------------
def reset_filters() -> None:
    """Button callback: new widget keys give every filter its starting value again."""
    st.session_state["filter_version"] += 1


def sidebar_filters() -> tuple[list[str], tuple[float, float], str]:
    """Draw the three filters and the reset button. Returns (sentiments, confidence range, keyword)."""
    version = st.session_state["filter_version"]
    with st.sidebar:
        st.subheader("Filters")
        sentiments = st.multiselect(
            "Sentiment",
            config.CLASS_ORDER,
            default=config.CLASS_ORDER,
            key=f"flt_sentiments_{version}",
            help="Show only the selected sentiment classes.",
        )
        low, high = st.slider(
            "Confidence range",
            0.0,
            1.0,
            config.DEFAULT_CONFIDENCE_RANGE,
            step=config.CONFIDENCE_STEP,
            key=f"flt_confidence_{version}",
            help="Confidence is the highest class probability. Raise the lower end to hide uncertain predictions.",
        )
        keyword = st.text_input(
            "Keyword",
            key=f"flt_keyword_{version}",
            placeholder="for example delayed",
            help="Show only tweets that contain this text (not case-sensitive). It also updates the charts.",
        )
        st.button("Reset filters", key="reset_filters", on_click=reset_filters)
    return sentiments, (low, high), keyword


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def donut_chart(summary: pd.DataFrame, total: int) -> go.Figure:
    """Donut of the three classes in the fixed sentiment colors."""
    fig = go.Figure(
        go.Pie(
            labels=[label.capitalize() for label in summary["sentiment"]],
            values=summary["count"].tolist(),
            text=[f"{percent:.1f}%" for percent in summary["percent"]],
            textinfo="label+text",
            textposition="outside",
            hole=0.55,
            sort=False,
            direction="clockwise",
            marker={
                "colors": theme.sentiment_color_list(summary["sentiment"]),
                "line": {"color": theme.CHARCOAL, "width": 2},
            },
            hovertemplate="%{label}: %{value:,} tweets<extra></extra>",
        )
    )
    theme.style_figure(fig, height=380)
    fig.update_layout(
        title_text="Sentiment distribution",
        showlegend=False,
        margin={"l": 30, "r": 30, "t": 60, "b": 30},
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br>tweets",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 18, "color": theme.CREAM},
    )
    return fig


def confidence_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of the confidence scores, stacked by predicted class."""
    fig = go.Figure()
    for label in config.CLASS_ORDER:
        part = df.loc[df[config.SENTIMENT_COLUMN].astype(str) == label, config.CONFIDENCE_COLUMN]
        fig.add_trace(
            go.Histogram(
                x=part,
                name=label.capitalize(),
                marker_color=theme.SENTIMENT_COLORS[label],
                xbins={"start": 0, "end": 1, "size": config.HISTOGRAM_BIN_SIZE},
                hovertemplate="Confidence %{x}: %{y:,} tweets<extra></extra>",
            )
        )
    theme.style_figure(fig, height=380)
    fig.update_layout(
        title_text="Confidence of the predictions",
        barmode="stack",
        bargap=0.05,
        legend={"orientation": "h", "y": -0.25},
    )
    fig.update_xaxes(range=[0, 1], title_text="Confidence (highest class probability)")
    fig.update_yaxes(title_text="Tweets")
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def show_kpis(values: dict[str, Any], loaded_total: int) -> None:
    """Four KPI cards: total tweets and the share of each class."""
    note = "after filters" if values["total"] != loaded_total else "all loaded tweets"
    cards = [("Tweets", f"{values['total']:,}", note)]
    for label in ("positive", "neutral", "negative"):
        cards.append(
            (label.capitalize(), f"{values['percents'][label]:.1f}%", f"{values['counts'][label]:,} tweets")
        )
    for column, (label, value, card_note) in zip(st.columns(4), cards):
        with column:
            st.markdown(theme.kpi_card(label, value, card_note), unsafe_allow_html=True)


def show_table(filtered: pd.DataFrame) -> None:
    """Searchable table (the sidebar keyword is the search), sortable by confidence."""
    st.subheader("Tweets")
    sort = st.selectbox("Sort by", config.TABLE_SORT_OPTIONS, key="table_sort")
    table, matching = dashboard.table_view(filtered, sort)
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            config.TEXT_COLUMN: st.column_config.TextColumn("Tweet", width="large"),
            config.SENTIMENT_COLUMN: st.column_config.TextColumn("Sentiment", width="small"),
            config.CONFIDENCE_COLUMN: st.column_config.ProgressColumn(
                "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
            ),
        },
    )
    if matching > len(table):
        st.caption(
            f"Showing the first {len(table):,} of {matching:,} matching tweets. "
            "Use the filters in the sidebar to narrow the list."
        )
    else:
        st.caption(f"Showing all {matching:,} matching tweets. Use the Keyword filter in the sidebar to search.")


def main() -> None:
    if not theme.require_results():
        theme.footer_note()
        st.stop()

    results = theme.get_results()
    labeled = results["labeled"]
    source = st.session_state.get("source_name") or "the uploaded file"
    st.caption(f"Predictions by {results['model_name']} for {len(labeled):,} tweets from {source}.")

    sentiments, confidence_range, keyword = sidebar_filters()
    filtered = dashboard.filter_tweets(labeled, sentiments, confidence_range, keyword)
    st.caption(f"Showing {len(filtered):,} of {len(labeled):,} tweets after the filters.")

    if filtered.empty:
        st.info(config.NO_MATCH_MESSAGE)
        theme.footer_note()
        st.stop()

    values = dashboard.kpis(filtered)
    show_kpis(values, len(labeled))

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            donut_chart(dashboard.sentiment_summary(filtered), values["total"]),
            theme=None,
            key="sentiment_donut",
        )
        st.caption("Share of tweets per predicted class. Positive is skin, neutral is gray, negative is brown.")
    with right:
        st.plotly_chart(confidence_histogram(filtered), theme=None, key="confidence_histogram")
        st.caption(
            f"Mean confidence {values['mean_confidence']:.2f}, median {values['median_confidence']:.2f}. "
            f"{values['low_confidence_pct']:.1f}% of these tweets are below "
            f"{config.LOW_CONFIDENCE_LIMIT:.2f}, so their label is less certain."
        )

        st.download_button(
        "Download these tweets as CSV",
        data=export.results_csv_bytes(filtered),
        file_name=export.results_filename(source, filtered=True),
        mime="text/csv",
        key="download_filtered",
        help="Only the tweets that match the current filters.",
    )
    show_table(filtered)
    theme.footer_note()


main()