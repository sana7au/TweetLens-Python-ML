"""Hashtags page (module M16, Day 4 Hour 4).

Shows, for the data loaded on the Upload and Analyze page:
  KPI cards, a Top-N bar chart, stacked sentiment bars for the same hashtags and a
  ranking table. The Top-N slider and the search box update everything at once.
'Trending' only means most frequent in the uploaded data, not platform-wide (NFR-13).
All calculations are in src.hashtags; this page only draws.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, hashtags, theme

theme.init_state()
theme.page_header(
    "Hashtags",
    "The most frequent hashtags in the analyzed tweets. 'Frequent' means frequent in this data, "
    "not platform-wide trends.",
)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def chart_height(rows: int) -> int:
    """Taller charts for more bars, so the labels never overlap."""
    return max(320, 32 * rows + 120)


def ranking_chart(table: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of the hashtag counts, most frequent at the top."""
    labels = ["#" + tag for tag in table["hashtag"]]
    fig = go.Figure(
        go.Bar(
            x=table["count"].tolist(),
            y=labels,
            orientation="h",
            marker_color=theme.CARAMEL,
            text=table["count"].tolist(),
            textposition="outside",
            cliponaxis=False,
            customdata=table["tweets"].to_numpy(),
            hovertemplate="%{y}: %{x:,} uses in %{customdata:,} tweets<extra></extra>",
        )
    )
    theme.style_figure(fig, height=chart_height(len(table)))
    fig.update_layout(title_text=f"Top {len(table)} hashtags", showlegend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Uses")
    return fig


def sentiment_chart(split: pd.DataFrame) -> go.Figure:
    """Stacked horizontal bars: sentiment split inside the same hashtags."""
    labels = ["#" + tag for tag in split["hashtag"]]
    fig = go.Figure()
    for label in config.CLASS_ORDER:
        fig.add_trace(
            go.Bar(
                x=split[label].tolist(),
                y=labels,
                orientation="h",
                name=label.capitalize(),
                marker_color=theme.SENTIMENT_COLORS[label],
                hovertemplate="%{y}, " + label + ": %{x:,}<extra></extra>",
            )
        )
    theme.style_figure(fig, height=chart_height(len(split)))
    fig.update_layout(
        title_text="Sentiment inside these hashtags",
        barmode="stack",
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Uses")
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def show_kpis(summary: dict) -> None:
    """Three KPI cards about hashtag use in the loaded data."""
    cards = [
        (
            "Tweets with a hashtag",
            f"{summary['tweets_with_hashtag']:,}",
            f"{summary['share_with_hashtag_pct']}% of {summary['tweets_total']:,} tweets",
        ),
        ("Hashtag uses", f"{summary['total_occurrences']:,}", "all occurrences"),
        ("Unique hashtags", f"{summary['unique_hashtags']:,}", "different hashtags"),
    ]
    for column, (label, value, note) in zip(st.columns(3), cards):
        with column:
            st.markdown(theme.kpi_card(label, value, note), unsafe_allow_html=True)


def main() -> None:
    if not theme.require_results():
        theme.footer_note()
        st.stop()

    results = theme.get_results()
    labeled = results["labeled"]
    source = st.session_state.get("source_name") or "the uploaded file"
    st.caption(
        f"Hashtags in {len(labeled):,} tweets from {source}. "
        f"Sentiment labels by {results.get('model_name', config.DEFAULT_MODEL)}."
    )

    analysis = hashtags.analyze_hashtags(labeled, config.DEFAULT_TOP_HASHTAGS)
    if not analysis["available"]:
        st.info(analysis["message"])  # TC15: friendly message, no error
        theme.footer_note()
        st.stop()

    show_kpis(analysis["summary"])

    left, right = st.columns(2)
    with left:
        top_n = st.slider(
            "Number of hashtags (Top N)",
            1,
            config.MAX_TOP_HASHTAGS,
            config.DEFAULT_TOP_HASHTAGS,
            key="hashtag_top_n",
            help="How many of the most frequent hashtags to show.",
        )
    with right:
        query = st.text_input(
            "Search hashtags",
            key="hashtag_search",
            placeholder="for example delayed",
            help="Shows only hashtags that contain this text (not case-sensitive, a leading # is ignored).",
        )

    matched = hashtags.search_hashtags(analysis["ranking"], query).head(top_n).reset_index(drop=True)
    if query.strip():
        found = len(hashtags.search_hashtags(analysis["ranking"], query))
        st.caption(f"{found:,} hashtags contain '{query.strip().lstrip('#')}'. Showing the top {len(matched):,}.")

    if matched.empty:
        st.info(config.NO_HASHTAG_MATCH_MESSAGE)
        theme.footer_note()
        st.stop()

    split = hashtags.sentiment_counts_for(labeled, matched["hashtag"].tolist())

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(ranking_chart(matched), theme=None, key="hashtag_ranking")
        st.caption("Number of times each hashtag is used. Hover a bar to see in how many tweets it appears.")
    with chart_right:
        st.plotly_chart(sentiment_chart(split), theme=None, key="hashtag_sentiment")
        st.caption(
            "The three colors of each bar add up to the bar on the left. "
            "Positive is skin, neutral is gray, negative is brown."
        )

    st.subheader("Ranking")
    table = matched.copy()
    table["hashtag"] = "#" + table["hashtag"]
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "hashtag": st.column_config.TextColumn("Hashtag"),
            "count": st.column_config.NumberColumn("Uses"),
            "tweets": st.column_config.NumberColumn("Tweets"),
        },
    )
    theme.footer_note()


main()