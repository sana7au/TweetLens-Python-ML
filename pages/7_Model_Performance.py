"""Model Performance page (module M17, Day 5 Hour 1).

Shows the saved test-set results of the trained models (FR-23, FR-24):
  accuracy, macro precision/recall/F1, per-class precision/recall/F1, the confusion matrix
  heatmap, and the comparison of all models. The dropdown switches the model.
The numbers are read from models/metrics.json and models/metrics_all_models.json (written
by python -m src.train); nothing is recomputed here, so the page always equals the files.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, evaluate, theme

theme.init_state()
theme.page_header(
    "Model Performance",
    "Accuracy, precision, recall, F1 and the confusion matrix on the unseen test set.",
)

COMPARISON_COLUMNS = {
    "model": "Model",
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "train_seconds": "Training time (s)",
    "predict_seconds": "Prediction time (s)",
    "setting": "Setting",
    "macro_f1_vs_logreg_pp": "Macro-F1 vs Logistic Regression (points)",
}


# ---------------------------------------------------------------------------
# Charts and tables
# ---------------------------------------------------------------------------
def confusion_heatmap(cm: Any, labels: list[str]) -> go.Figure:
    """Heatmap of the confusion matrix. Color = share of the true class, text = count and share."""
    matrix = np.asarray(cm)
    sums = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(matrix, sums, out=np.zeros(matrix.shape, dtype=float), where=sums > 0)
    names = [str(label).capitalize() for label in labels]

    fig = go.Figure(
        go.Heatmap(
            z=shares.tolist(),
            x=names,
            y=names,
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=3,
            ygap=3,
            colorscale=[[0.0, theme.BLACK], [1.0, theme.CARAMEL]],
            customdata=matrix.tolist(),
            hovertemplate="True %{y}, predicted %{x}: %{customdata:,} tweets (%{z:.1%} of the true class)<extra></extra>",
        )
    )
    for i, true_name in enumerate(names):
        for j, predicted_name in enumerate(names):
            fig.add_annotation(
                x=predicted_name,
                y=true_name,
                text=f"{int(matrix[i, j]):,}<br>({shares[i, j] * 100:.1f}%)",
                showarrow=False,
                font={"color": theme.BLACK if shares[i, j] > 0.6 else theme.CREAM, "size": 14},
            )
    theme.style_figure(fig, height=420)
    fig.update_layout(title_text="Confusion matrix (test set)")
    fig.update_xaxes(title_text="Predicted class", side="bottom")
    fig.update_yaxes(title_text="True class", autorange="reversed")
    return fig


def per_class_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support."""
    rows = [
        {
            "Class": label.capitalize(),
            "Precision": round(values["precision"], 4),
            "Recall": round(values["recall"], 4),
            "F1": round(values["f1"], 4),
            "Support": int(values["support"]),
        }
        for label, values in metrics["per_class"].items()
    ]
    return pd.DataFrame(rows)


def comparison_chart(table: pd.DataFrame) -> go.Figure:
    """Grouped bars: accuracy and macro-F1 of every model."""
    names = table["model"].tolist()
    fig = go.Figure()
    for column, label, color in (
        ("accuracy", "Accuracy", theme.CARAMEL),
        ("macro_f1", "Macro-F1", theme.SKIN),
    ):
        fig.add_trace(
            go.Bar(
                x=names,
                y=table[column].tolist(),
                name=label,
                marker_color=color,
                text=[f"{value:.3f}" for value in table[column]],
                textposition="outside",
                cliponaxis=False,
            )
        )
    theme.style_figure(fig, height=400)
    fig.update_layout(
        title_text="Accuracy and macro-F1 of the trained models",
        barmode="group",
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_yaxes(range=[0, 1.1], title_text="Score")
    return fig


def comparison_display(table: pd.DataFrame) -> pd.DataFrame:
    """Comparison table with readable column names and rounded scores."""
    present = [column for column in COMPARISON_COLUMNS if column in table.columns]
    shown = table[present].copy()
    for column in ("accuracy", "macro_f1"):
        if column in shown.columns:
            shown[column] = shown[column].round(4)
    return shown.rename(columns=COMPARISON_COLUMNS)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def show_cards(metrics: dict[str, Any], model_name: str) -> None:
    """Four KPI cards. For the primary model the notes compare the numbers with the targets (O3)."""
    accuracy_note = f"{metrics['test_rows']:,} unseen tweets"
    f1_note = "mean of the 3 class F1 scores"
    if model_name == config.DEFAULT_MODEL:
        targets = evaluate.meets_targets(metrics)
        accuracy_note = f"target {config.TARGET_ACCURACY:.2f}: {'met' if targets['accuracy_ok'] else 'not met'}"
        f1_note = f"target {config.TARGET_MACRO_F1:.2f}: {'met' if targets['macro_f1_ok'] else 'not met'}"

    cards = [
        ("Accuracy", f"{metrics['accuracy']:.4f}", accuracy_note),
        ("Macro-F1", f"{metrics['macro_f1']:.4f}", f1_note),
        ("Macro precision", f"{metrics['macro_precision']:.4f}", "mean over the 3 classes"),
        ("Macro recall", f"{metrics['macro_recall']:.4f}", "mean over the 3 classes"),
    ]
    for column, (label, value, note) in zip(st.columns(4), cards):
        with column:
            st.markdown(theme.kpi_card(label, value, note), unsafe_allow_html=True)


def show_comparison(table: pd.DataFrame) -> None:
    """Comparison of all models (FR-24) with the 3-point rule from the plan."""
    st.subheader("Model comparison")
    if len(table) < 2:
        st.caption("Only the primary model is available here, so there is nothing to compare.")
        return

    st.dataframe(comparison_display(table), hide_index=True)
    st.plotly_chart(comparison_chart(table), theme=None, key="model_comparison_chart")

    best = table.loc[table["macro_f1"].idxmax(), "model"]
    st.caption(
        f"All models use the same train/test split and the same TF-IDF features. Highest macro-F1: {best}. "
        f"{config.DEFAULT_MODEL} stays the default because it is fast, gives probabilities and is easy to explain."
    )
    if "macro_f1_vs_logreg_pp" in table.columns:
        beating = table[table["macro_f1_vs_logreg_pp"] > config.MACRO_F1_REPORT_MARGIN_PP]
        for _, row in beating.iterrows():
            st.info(
                f"{row['model']} beats {config.DEFAULT_MODEL} by {row['macro_f1_vs_logreg_pp']:.2f} points of "
                "macro-F1. This is reported honestly in the project report."
            )


def main() -> None:
    try:
        all_metrics = evaluate.load_all_metrics()
        comparison = evaluate.load_comparison_table()
    except (FileNotFoundError, ValueError):
        st.info(config.NO_METRICS_MESSAGE)
        theme.footer_note()
        st.stop()

    options = list(all_metrics)
    default_index = options.index(config.DEFAULT_MODEL) if config.DEFAULT_MODEL in options else 0
    model_name = st.selectbox(
        "Model",
        options,
        index=default_index,
        key="perf_model",
        help="Switch the model to see its accuracy, per-class scores and confusion matrix.",
    )
    metrics = all_metrics[model_name]

    st.caption(
        f"Measured once on the unseen test split ({metrics['test_rows']:,} tweets). The TF-IDF vectorizer "
        "was fitted on the training split only, so no test information leaked into training."
    )
    show_cards(metrics, model_name)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            confusion_heatmap(metrics["confusion_matrix"], metrics["labels"]),
            theme=None,
            key="confusion_heatmap",
        )
        st.caption("Rows are the true classes, columns the predicted classes. The diagonal holds the correct predictions.")
    with right:
        st.markdown("**Per-class results**")
        st.dataframe(per_class_table(metrics), hide_index=True)
        st.caption(
            "Precision: of the tweets predicted as a class, how many truly belong to it. "
            "Recall: of the tweets of a class, how many were found. F1 balances the two."
        )

    show_comparison(comparison)
    theme.footer_note()


main()