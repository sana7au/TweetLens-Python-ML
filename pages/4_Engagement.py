"""Engagement page (module M16, Day 4 Hour 4).

Shows, for the data loaded on the Upload and Analyze page:
  KPI cards for one metric (likes, reposts or likes + reposts), the average per tweet by
  sentiment, a summary table and the most engaged tweets.
Without likes and reposts columns the page shows an information message (TC17).
All calculations are in src.engagement; this page only draws.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, engagement, theme

theme.init_state()
theme.page_header(
    "Engagement",
    "Likes and reposts, overall and by sentiment. Engagement means likes + reposts of a tweet.",
)


def label_of(metric: str) -> str:
    return config.METRIC_LABELS.get(metric, metric.capitalize())


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def sentiment_chart(by_sentiment: pd.DataFrame, metric: str) -> go.Figure:
    """Average value of the chosen metric per sentiment class."""
    values = by_sentiment[f"mean_{metric}"].tolist()
    fig = go.Figure(
        go.Bar(
            x=[label.capitalize() for label in by_sentiment["sentiment"]],
            y=values,
            marker_color=theme.sentiment_color_list(by_sentiment["sentiment"]),
            text=[f"{value:.2f}" for value in values],
            textposition="outside",
            cliponaxis=False,
            customdata=by_sentiment["tweets"].to_numpy(),
            hovertemplate="%{x}: %{y:.2f} per tweet (%{customdata:,} tweets)<extra></extra>",
        )
    )
    theme.style_figure(fig, height=360)
    fig.update_layout(
        title_text=f"Average {label_of(metric).lower()} per tweet by sentiment",
        showlegend=False,
    )
    fig.update_yaxes(title_text="Average per tweet", rangemode="tozero")
    return fig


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

    base = engagement.analyze_engagement(labeled)
    if not base["available"]:
        st.info(base["message"])  # TC17: information message, no error
        theme.footer_note()
        st.stop()

    st.caption(
        f"Engagement of {base['tweets_total']:,} tweets from {source}. "
        f"Sentiment labels by {results.get('model_name', config.DEFAULT_MODEL)}."
    )
    for note in base["notes"]:
        st.info(note)

    options = base["metric_options"]
    if st.session_state.get("engagement_metric") not in options:
        st.session_state.pop("engagement_metric", None)  # a new file may offer other metrics

    left, right = st.columns(2)
    with left:
        metric = st.selectbox(
            "Metric",
            options,
            index=options.index(base["default_metric"]),
            key="engagement_metric",
            help="likes, reposts, or engagement (likes + reposts) when both columns exist.",
        )
    with right:
        top_n = st.slider(
            "Number of top tweets",
            1,
            config.MAX_TOP_TWEETS,
            config.DEFAULT_TOP_TWEETS,
            key="engagement_top_n",
            help="How many of the most engaged tweets to list.",
        )

    summary = base["summary"].set_index("metric")
    row = summary.loc[metric]
    cards = [
        ("Total", f"{int(row['total']):,}", f"{label_of(metric).lower()} in all tweets"),
        ("Mean", f"{float(row['mean']):.2f}", "per tweet"),
        ("Median", f"{float(row['median']):.2f}", "per tweet"),
        ("Highest", f"{int(row['max']):,}", "for a single tweet"),
    ]
    for column, (label, value, note) in zip(st.columns(4), cards):
        with column:
            st.markdown(theme.kpi_card(label, value, note), unsafe_allow_html=True)

    nonzero, total = int(row["nonzero_tweets"]), base["tweets_total"]
    share = nonzero / total * 100 if total else 0.0
    st.caption(
        f"{nonzero:,} of {total:,} tweets ({share:.1f}%) have a value above 0. "
        "A few widely shared tweets can pull the mean far above the median."
    )

    chart_column, table_column = st.columns(2)
    with chart_column:
        if base["by_sentiment"] is not None:
            st.plotly_chart(sentiment_chart(base["by_sentiment"], metric), theme=None, key="engagement_by_sentiment")
            st.caption("Positive is skin, neutral is gray, negative is brown. Hover a bar to see the tweet count.")
    with table_column:
        st.markdown("**Summary of all metrics**")
        st.dataframe(base["summary"], hide_index=True)

    st.subheader(f"Top {top_n} tweets by {label_of(metric).lower()}")
    top = engagement.top_engaged_tweets(labeled, top_n, metric)
    if top.empty:
        st.info(config.NO_TOP_TWEETS_MESSAGE)
    else:
        st.dataframe(
            top.drop(columns=["tweet_id"], errors="ignore"),
            hide_index=True,
            column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                config.TEXT_COLUMN: st.column_config.TextColumn("Tweet", width="large"),
                config.SENTIMENT_COLUMN: st.column_config.TextColumn("Sentiment", width="small"),
            },
        )
    theme.footer_note()


main()