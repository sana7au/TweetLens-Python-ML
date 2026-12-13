"""Live Predictor page (module M17, Day 5 Hour 1).

Type one tweet, see the predicted sentiment, the confidence and the probability of every
class. The model can be chosen (FR-11, FR-22). Problems such as empty text, a text with only
links, or a missing model file show readable messages, never a traceback (TC21).
The prediction itself is src.predict.predict_text; the models are loaded once through
theme.load_artifacts (st.cache_resource).
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from src import config, predict, theme

theme.init_state()
theme.page_header(
    "Live Predictor",
    "Type a tweet and see the predicted sentiment with the probability of every class.",
)

DISPLAY_ORDER = ["positive", "neutral", "negative"]  # top to bottom in the chart


def set_example(text: str) -> None:
    """Button callback: put an example into the text box (runs before the box is drawn)."""
    st.session_state["live_text"] = text


def probability_chart(probabilities: dict[str, float]) -> go.Figure:
    """Horizontal bars with the probability of each class in the fixed sentiment colors."""
    values = [float(probabilities[label]) for label in DISPLAY_ORDER]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=[label.capitalize() for label in DISPLAY_ORDER],
            orientation="h",
            marker_color=theme.sentiment_color_list(DISPLAY_ORDER),
            text=[f"{value * 100:.1f}%" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    theme.style_figure(fig, height=300)
    fig.update_layout(title_text="Probability of each class", showlegend=False)
    fig.update_xaxes(range=[0, 1.15], tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%", title_text="Probability")
    fig.update_yaxes(autorange="reversed")
    return fig


def show_result(result: dict[str, Any]) -> None:
    """Cards, probability bars and short explanations for one prediction."""
    cards = [
        ("Sentiment", result["sentiment"].capitalize(), "predicted class"),
        ("Confidence", f"{result['confidence'] * 100:.1f}%", "highest class probability"),
    ]
    for column, (label, value, note) in zip(st.columns(2), cards):
        with column:
            st.markdown(theme.kpi_card(label, value, note), unsafe_allow_html=True)

    st.plotly_chart(probability_chart(result["probabilities"]), theme=None, key="live_probabilities")
    st.caption("The three probabilities add up to 100%. The longest bar is the predicted class.")
    st.caption(f"Model: {result['model']}. Text after cleaning: `{result['clean_text']}`")

    if result["confidence"] < config.LOW_CONFIDENCE_LIMIT:
        st.info(
            f"The model is not very sure about this tweet (confidence below {config.LOW_CONFIDENCE_LIMIT:.2f}). "
            "Treat the label with care."
        )
    st.caption(config.DOMAIN_NOTE)


def main() -> None:
    if not theme.models_ready():
        st.error(
            "The trained model files were not found. Run `python -m src.train` once in the project "
            "folder, then reload this page."
        )
        theme.footer_note()
        st.stop()

    options = predict.available_models()
    current = st.session_state.get("model_name", config.DEFAULT_MODEL)
    if current not in options:
        current = options[0]
    model_name = st.selectbox(
        "Model",
        options,
        index=options.index(current),
        key="live_model",
        help="Logistic Regression is the primary model. KNN, Decision Tree and ANN are the comparison models.",
    )

    st.write("Try an example:")
    for column, (kind, label, text) in zip(st.columns(len(config.LIVE_EXAMPLES)), config.LIVE_EXAMPLES):
        with column:
            st.button(label, key=f"example_{kind}", on_click=set_example, args=(text,))

    text = st.text_area(
        "Tweet text",
        key="live_text",
        max_chars=config.MAX_SINGLE_TEXT_CHARS,
        height=130,
        placeholder="Type or paste a tweet here, then press Ctrl+Enter or click outside the box.",
    )
    st.caption(f"{len(text):,} of {config.MAX_SINGLE_TEXT_CHARS:,} characters.")

    if not text.strip():
        st.info(config.LIVE_EMPTY_MESSAGE)  # TC21: empty text asks for text
        theme.footer_note()
        st.stop()

    try:
        vectorizer, model = theme.load_artifacts(model_name)
        result = predict.predict_text(text, model_name, model=model, vectorizer=vectorizer)
    except FileNotFoundError as error:
        st.error(str(error))
        theme.footer_note()
        st.stop()
    except ValueError as error:
        st.warning(str(error))
        theme.footer_note()
        st.stop()

    show_result(result)
    theme.footer_note()


main()