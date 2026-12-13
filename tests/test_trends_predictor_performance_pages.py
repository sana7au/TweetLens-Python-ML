"""Tests for pages 5, 6 and 7 and the loaders in src/evaluate.py (module M17: TC13, TC18, TC21)."""

import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config, predict
from src.evaluate import (
    compute_metrics,
    comparison_from_metrics,
    load_all_metrics,
    load_comparison_table,
    load_metrics,
    save_metrics,
)

TREND_PAGE = str(config.ROOT_DIR / "pages" / "5_Time_Trends.py")
LIVE_PAGE = str(config.ROOT_DIR / "pages" / "6_Live_Predictor.py")
PERF_PAGE = str(config.ROOT_DIR / "pages" / "7_Model_Performance.py")
TIMEOUT = 90

TEXT = config.TEXT_COLUMN
SENT = config.SENTIMENT_COLUMN
CREATED = config.CREATED_AT_COLUMN


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def open_page(path: str, labeled: pd.DataFrame | None = None) -> AppTest:
    app = AppTest.from_file(path, default_timeout=TIMEOUT)
    if labeled is not None:
        app.session_state["results"] = {
            "ok": True,
            "labeled": labeled,
            "summary": {"rows_out": len(labeled)},
            "model_name": config.DEFAULT_MODEL,
        }
        app.session_state["source_name"] = "demo.csv"
    return app.run()


def kpi_values(app: AppTest) -> dict:
    html = " ".join(element.value for element in app.markdown)
    return dict(re.findall(r'tl-kpi-label">([^<]+)</div><div class="tl-kpi-value">([^<]+)</div>', html))


def make_dated() -> pd.DataFrame:
    """6 tweets, 5 with a valid date. Days: 11-02 (2), 11-03 (1), 11-09 (1), 11-10 (1). Weeks: 3 and 2."""
    return pd.DataFrame(
        {
            TEXT: ["a", "b", "c", "d", "e", "f"],
            SENT: ["negative", "positive", "neutral", "negative", "positive", "negative"],
            CREATED: pd.to_datetime(
                ["2026-11-02 08:00", "2026-11-02 20:00", "2026-11-03 10:00", None, "2026-11-09 09:00", "2026-11-10 12:00"],
                utc=True,
            ),
        }
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_frequency_labels_match_the_trend_frequencies():
    assert list(config.TREND_FREQUENCY_LABELS) == config.TREND_FREQUENCIES
    assert {kind for kind, _, _ in config.LIVE_EXAMPLES} == {"positive", "negative", "neutral"}


# ---------------------------------------------------------------------------
# Time Trends page (TC18)
# ---------------------------------------------------------------------------
def test_trends_page_without_data_shows_a_friendly_message():
    app = open_page(TREND_PAGE)
    assert not app.exception
    assert any("No data has been analyzed yet" in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_tc18_trends_page_counts_valid_dates_and_ignores_the_invalid_one():
    app = open_page(TREND_PAGE, make_dated())
    assert not app.exception

    values = kpi_values(app)
    assert values["Tweets with a date"] == "5"
    assert values["Ignored"] == "1"
    assert values["First date"] == "2026-11-02"
    assert values["Last date"] == "2026-11-10"
    assert any("ignored on this page" in caption.value for caption in app.caption)
    assert len(app.get("plotly_chart")) == 1

    table = app.dataframe[0].value
    assert list(table.columns) == ["Day", "Negative", "Neutral", "Positive", "Total"]
    assert len(table) == 9  # 11-02 to 11-10, empty days are listed with 0
    assert table["Total"].sum() == 5


def test_week_toggle_groups_by_monday():
    app = open_page(TREND_PAGE, make_dated())
    app.radio(key="trend_freq").set_value("Week").run()
    assert not app.exception

    table = app.dataframe[0].value
    assert list(table.columns)[0] == "Week starting"
    assert table["Week starting"].tolist() == ["2026-11-02", "2026-11-09"]
    assert table["Total"].tolist() == [3, 2]
    assert len(app.get("plotly_chart")) == 1


def test_trends_page_without_a_date_column_shows_an_information_message():
    app = open_page(TREND_PAGE, make_dated().drop(columns=[CREATED]))
    assert not app.exception
    assert not app.error
    assert any(config.NO_TIMESTAMPS_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_trends_page_without_a_valid_date_shows_an_information_message():
    labeled = pd.DataFrame({TEXT: ["a", "b"], SENT: ["neutral", "neutral"], CREATED: ["bad", None]})
    app = open_page(TREND_PAGE, labeled)
    assert not app.exception
    assert any(config.NO_VALID_DATES_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


# ---------------------------------------------------------------------------
# Live Predictor page (TC21)
# ---------------------------------------------------------------------------
needs_models = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists()),
    reason="run python -m src.train first",
)


@needs_models
def test_live_page_starts_with_a_message_asking_for_text():
    app = open_page(LIVE_PAGE)
    assert not app.exception
    assert any(config.LIVE_EMPTY_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0
    assert app.selectbox(key="live_model").value == config.DEFAULT_MODEL


@needs_models
def test_tc21_whitespace_only_text_asks_for_text():
    app = open_page(LIVE_PAGE)
    app.text_area(key="live_text").input("   ").run()
    assert not app.exception
    assert any("type a tweet" in info.value.lower() for info in app.info)
    assert len(app.get("plotly_chart")) == 0


@needs_models
def test_obvious_sentences_get_sensible_labels_and_probability_bars():
    app = open_page(LIVE_PAGE)
    app.text_area(key="live_text").input("thank you so much great flight").run()
    assert not app.exception
    values = kpi_values(app)
    assert values["Sentiment"] == "Positive"
    assert re.fullmatch(r"\d+\.\d%", values["Confidence"])
    assert len(app.get("plotly_chart")) == 1

    app.text_area(key="live_text").input("worst airline ever my bag is lost and flight delayed").run()
    assert kpi_values(app)["Sentiment"] == "Negative"


@needs_models
def test_tc21_a_300_character_text_returns_a_prediction():
    text = ("great flight " * 25)[:300]
    assert len(text) == 300
    app = open_page(LIVE_PAGE)
    app.text_area(key="live_text").input(text).run()
    assert not app.exception
    assert not app.warning
    assert kpi_values(app)["Sentiment"] in {label.capitalize() for label in config.CLASS_ORDER}


@needs_models
def test_text_with_only_a_link_shows_a_warning_not_a_traceback():
    app = open_page(LIVE_PAGE)
    app.text_area(key="live_text").input("https://t.co/abc @united").run()
    assert not app.exception
    assert len(app.warning) == 1
    assert "no words" in app.warning[0].value
    assert len(app.get("plotly_chart")) == 0


@needs_models
@pytest.mark.parametrize(("kind", "label", "text"), config.LIVE_EXAMPLES)
def test_example_buttons_fill_the_box_and_predict(kind, label, text):
    app = open_page(LIVE_PAGE)
    app.button(key=f"example_{kind}").click().run()
    assert not app.exception
    assert app.text_area(key="live_text").value == text
    assert kpi_values(app)["Sentiment"] in {name.capitalize() for name in config.CLASS_ORDER}
    assert len(app.get("plotly_chart")) == 1


@needs_models
def test_every_available_model_can_be_selected():
    app = open_page(LIVE_PAGE)
    app.text_area(key="live_text").input("not happy with the service").run()
    for name in predict.available_models():
        app.selectbox(key="live_model").select(name).run()
        assert not app.exception
        assert kpi_values(app)["Sentiment"] in {label.capitalize() for label in config.CLASS_ORDER}
        assert any(f"Model: {name}" in caption.value for caption in app.caption)


def test_live_page_stops_with_a_message_when_the_model_files_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTORIZER_PATH", tmp_path / "missing_vectorizer.joblib")
    app = open_page(LIVE_PAGE)
    assert not app.exception
    assert len(app.error) == 1
    assert "python -m src.train" in app.error[0].value
    assert len(app.text_area) == 0


# ---------------------------------------------------------------------------
# Model Performance page and loaders (TC13)
# ---------------------------------------------------------------------------
@pytest.fixture()
def metrics_files(tmp_path, monkeypatch):
    """Two models with known predictions, saved in temporary files that the page will read."""
    labels = config.CLASS_ORDER
    y_true = ["negative"] * 6 + ["neutral"] * 3 + ["positive"] * 3
    lr_pred = ["negative"] * 5 + ["neutral"] + ["neutral"] * 2 + ["negative"] + ["positive"] * 3
    tree_pred = ["negative"] * 4 + ["neutral"] * 2 + ["neutral"] + ["negative"] * 2 + ["positive"] * 2 + ["neutral"]

    lr = compute_metrics(y_true, lr_pred, labels)
    tree = compute_metrics(y_true, tree_pred, labels)
    ordered = {"Logistic Regression": lr, "Decision Tree": tree}

    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(config, "MODEL_METRICS_PATH", tmp_path / "metrics_all_models.json")
    monkeypatch.setattr(config, "MODEL_COMPARISON_PATH", tmp_path / "model_comparison.csv")

    save_metrics(lr, config.METRICS_PATH)
    save_metrics({"Decision Tree": tree, "Logistic Regression": lr}, config.MODEL_METRICS_PATH)  # reversed on purpose

    table = comparison_from_metrics(ordered)
    table["train_seconds"] = [0.5, 1.5]
    table["predict_seconds"] = [0.01, 0.02]
    table["setting"] = ["C=1, balanced", "max_depth=20, balanced"]
    table["macro_f1_vs_logreg_pp"] = ((table["macro_f1"] - table["macro_f1"].iloc[0]) * 100).round(2)
    table.to_csv(config.MODEL_COMPARISON_PATH, index=False)
    return {"lr": lr, "tree": tree}


def test_loaders_return_models_in_registry_order(metrics_files):
    metrics = load_all_metrics()
    assert list(metrics) == ["Logistic Regression", "Decision Tree"]
    assert metrics["Decision Tree"]["accuracy"] == metrics_files["tree"]["accuracy"]
    assert load_comparison_table()["model"].tolist() == ["Logistic Regression", "Decision Tree"]


def test_loaders_fall_back_to_the_primary_metrics_file(metrics_files, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_METRICS_PATH", tmp_path / "missing_all.json")
    monkeypatch.setattr(config, "MODEL_COMPARISON_PATH", tmp_path / "missing_table.csv")

    assert list(load_all_metrics()) == ["Logistic Regression"]
    table = load_comparison_table()
    assert table["model"].tolist() == ["Logistic Regression"]
    assert table["accuracy"].iloc[0] == metrics_files["lr"]["accuracy"]


def test_loaders_raise_when_no_metrics_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "none.json")
    monkeypatch.setattr(config, "MODEL_METRICS_PATH", tmp_path / "none_all.json")
    monkeypatch.setattr(config, "MODEL_COMPARISON_PATH", tmp_path / "none.csv")
    with pytest.raises(FileNotFoundError):
        load_all_metrics()


def test_tc13_page_values_equal_the_saved_metrics(metrics_files):
    app = open_page(PERF_PAGE)
    assert not app.exception

    lr = metrics_files["lr"]
    values = kpi_values(app)
    assert values["Accuracy"] == f"{lr['accuracy']:.4f}"
    assert values["Macro-F1"] == f"{lr['macro_f1']:.4f}"
    assert values["Macro precision"] == f"{lr['macro_precision']:.4f}"
    assert values["Macro recall"] == f"{lr['macro_recall']:.4f}"
    assert app.selectbox(key="perf_model").options == ["Logistic Regression", "Decision Tree"]


def test_page_shows_per_class_table_heatmap_and_comparison(metrics_files):
    app = open_page(PERF_PAGE)
    per_class = app.dataframe[0].value
    assert list(per_class.columns) == ["Class", "Precision", "Recall", "F1", "Support"]
    assert per_class["Class"].tolist() == ["Negative", "Neutral", "Positive"]
    assert per_class["Support"].sum() == metrics_files["lr"]["test_rows"] == 12

    comparison = app.dataframe[1].value
    assert comparison["Model"].tolist() == ["Logistic Regression", "Decision Tree"]
    assert "Accuracy" in comparison.columns and "Training time (s)" in comparison.columns
    assert len(app.get("plotly_chart")) == 2  # heatmap and comparison chart


def test_model_dropdown_switches_the_numbers(metrics_files):
    app = open_page(PERF_PAGE)
    app.selectbox(key="perf_model").select("Decision Tree").run()
    assert not app.exception

    tree = metrics_files["tree"]
    values = kpi_values(app)
    assert values["Accuracy"] == f"{tree['accuracy']:.4f}"
    assert values["Macro-F1"] == f"{tree['macro_f1']:.4f}"
    assert len(app.dataframe) == 2  # the comparison table stays


def test_page_with_only_the_primary_model_has_no_comparison(metrics_files, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_METRICS_PATH", tmp_path / "missing_all.json")
    monkeypatch.setattr(config, "MODEL_COMPARISON_PATH", tmp_path / "missing_table.csv")

    app = open_page(PERF_PAGE)
    assert not app.exception
    assert app.selectbox(key="perf_model").options == ["Logistic Regression"]
    assert len(app.get("plotly_chart")) == 1  # only the heatmap
    assert len(app.dataframe) == 1
    assert any("Only the primary model" in caption.value for caption in app.caption)


def test_page_without_metric_files_shows_an_information_message(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "none.json")
    monkeypatch.setattr(config, "MODEL_METRICS_PATH", tmp_path / "none_all.json")
    monkeypatch.setattr(config, "MODEL_COMPARISON_PATH", tmp_path / "none.csv")

    app = open_page(PERF_PAGE)
    assert not app.exception
    assert not app.error
    assert any(config.NO_METRICS_MESSAGE in info.value for info in app.info)
    assert len(app.get("plotly_chart")) == 0


@pytest.mark.skipif(not config.METRICS_PATH.exists(), reason="run python -m src.train first")
def test_tc13_real_page_equals_the_real_metrics_json():
    saved = load_metrics()
    app = open_page(PERF_PAGE)
    assert not app.exception
    values = kpi_values(app)
    assert values["Accuracy"] == f"{saved['accuracy']:.4f}"
    assert values["Macro-F1"] == f"{saved['macro_f1']:.4f}"
    assert sum(app.dataframe[0].value["Support"]) == saved["test_rows"]