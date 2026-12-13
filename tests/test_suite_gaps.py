"""Extra tests that close the gaps of the suite (module M19): leakage, limits, documentation, secrets."""

import ast
import re
import time

import numpy as np
import pandas as pd
import pytest

from src import config, features, predict
from src.export import build_template_csv
from src.preprocess import clean_text, has_negation
from src.trends import run_pipeline

TRAIN = ["good flight", "good service", "bad delay", "bad service", "good trip"]

needs_models = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists()),
    reason="run python -m src.train first",
)
needs_split = pytest.mark.skipif(
    not (config.VECTORIZER_PATH.exists() and config.TRAIN_DATA_PATH.exists() and config.TEST_DATA_PATH.exists()),
    reason="run python -m src.train first",
)


# ---------------------------------------------------------------------------
# No data leakage (guideline rule, objective O2)
# ---------------------------------------------------------------------------
def test_transforming_other_texts_never_changes_the_fitted_vectorizer():
    vec = features.fit_vectorizer(TRAIN)
    idf_before = vec.idf_.copy()
    vocabulary_before = dict(vec.vocabulary_)

    vec.transform(["zebra good", "zebra bad", "completely new words only"])

    assert np.array_equal(idf_before, vec.idf_)
    assert vec.vocabulary_ == vocabulary_before


def test_fitting_on_train_plus_test_would_change_the_idf_weights():
    clean = features.fit_vectorizer(TRAIN)
    leaky = features.fit_vectorizer(TRAIN + ["good good", "bad bad"])

    clean_idf = dict(zip(clean.get_feature_names_out(), clean.idf_))
    leaky_idf = dict(zip(leaky.get_feature_names_out(), leaky.idf_))
    assert clean_idf != leaky_idf  # this is exactly the leak that fitting on the training split avoids


@needs_split
def test_saved_vectorizer_equals_a_refit_on_the_training_split_only():
    train_df, _ = features.load_split()
    saved = features.load_vectorizer()
    refit = features.fit_vectorizer(train_df[config.CLEAN_TEXT_COLUMN].astype(str))

    assert saved.vocabulary_ == refit.vocabulary_
    assert np.allclose(saved.idf_, refit.idf_)


@needs_split
def test_train_and_test_rows_do_not_overlap():
    train_df, test_df = features.load_split()
    assert "tweet_id" in train_df.columns and "tweet_id" in test_df.columns
    assert set(train_df["tweet_id"]).isdisjoint(set(test_df["tweet_id"]))
    assert len(train_df) > len(test_df) > 0


# ---------------------------------------------------------------------------
# Preprocessing properties
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tweet",
    [
        "Check this https://t.co/abc @United #Delayed!!",
        "Fish &amp; chips, it’s FINE!!!",
        "can't believe it's not working #fail",
        "snake_case and 100% sure?",
    ],
)
def test_cleaning_twice_gives_the_same_result(tweet):
    once = clean_text(tweet)
    assert clean_text(once) == once


@pytest.mark.parametrize(
    "tweet",
    ["I can't go", "never again", "no thanks", "nobody helped me", "this isn't good", "cannot log in"],
)
def test_negations_survive_cleaning(tweet):
    assert has_negation(clean_text(tweet))


# ---------------------------------------------------------------------------
# Pipeline limits and integration
# ---------------------------------------------------------------------------
def test_template_goes_through_every_analysis():
    pytest.importorskip("sklearn")
    if not (config.VECTORIZER_PATH.exists() and config.LOGREG_PATH.exists()):
        pytest.skip("run python -m src.train first")

    result = run_pipeline(build_template_csv())
    assert result["ok"] is True
    assert result["summary"]["rows_out"] == 3
    assert len(result["labeled"]) == 3
    assert result["hashtags"]["available"] is True
    assert result["engagement"]["metric_options"] == ["likes", "reposts", "engagement"]
    assert result["trends"]["available"] is True
    assert result["trends"]["table"]["total"].sum() == 3


@needs_models
def test_nfr15_a_20000_row_file_is_processed():
    n = 20_000
    data = pd.DataFrame({"text": [f"flight number {i} was great thanks #tag{i % 50}" for i in range(n)]})
    raw = data.to_csv(index=False).encode("utf-8")
    assert len(raw) < config.MAX_UPLOAD_BYTES

    predict.get_vectorizer()
    predict.get_model()
    started = time.perf_counter()
    result = run_pipeline(raw)
    seconds = time.perf_counter() - started

    assert result["ok"] is True
    assert result["summary"]["rows_in"] == n
    assert result["summary"]["rows_out"] == n
    assert result["hashtags"]["summary"]["unique_hashtags"] == 50
    assert seconds < 60  # generous limit; the plan only requires that 20,000 rows work


@needs_models
def test_single_prediction_equals_batch_prediction_for_every_model():
    text = "not happy with the service, delayed again!!"
    for name in predict.available_models():
        single = predict.predict_text(text, name)
        batch = predict.predict_dataframe(pd.DataFrame({config.TEXT_COLUMN: [text]}), name)
        expected = batch[config.PROBABILITY_COLUMNS].iloc[0].to_numpy(dtype=float)
        got = [single["probabilities"][label] for label in config.CLASS_ORDER]
        assert np.allclose(got, expected), name


@needs_split
def test_label_and_confidence_agree_with_the_probabilities_for_every_model():
    _, test_df = features.load_split()
    batch = test_df[[config.TEXT_COLUMN]].head(50)
    for name in predict.available_models():
        out = predict.predict_dataframe(batch, name)
        probs = out[config.PROBABILITY_COLUMNS].to_numpy()
        assert np.allclose(out[config.CONFIDENCE_COLUMN], probs.max(axis=1)), name
        assert out[config.SENTIMENT_COLUMN].tolist() == [config.CLASS_ORDER[i] for i in probs.argmax(axis=1)], name


# ---------------------------------------------------------------------------
# Code quality and repository hygiene (NFR-07, NFR-08, NFR-03)
# ---------------------------------------------------------------------------
def test_every_source_module_has_a_docstring():
    missing = []
    for path in sorted((config.ROOT_DIR / "src").glob("*.py")):
        if path.name == "__init__.py":
            continue
        if not ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))):
            missing.append(path.name)
    assert missing == []


def test_every_page_has_a_docstring_and_the_plan_file_names():
    names = sorted(p.name for p in (config.ROOT_DIR / "pages").glob("*.py"))
    assert len(names) == 8
    for name in names:
        source = (config.ROOT_DIR / "pages" / name).read_text(encoding="utf-8")
        assert ast.get_docstring(ast.parse(source)), name


def test_no_hard_coded_secrets_in_the_code():
    pattern = re.compile(r"(api[_-]?key|passw(or)?d|secret)\s*[:=]\s*[\"'][^\"']+[\"']", re.IGNORECASE)
    files = [config.ROOT_DIR / "app.py", config.ROOT_DIR / ".streamlit" / "config.toml"]
    files += list((config.ROOT_DIR / "src").glob("*.py"))
    files += list((config.ROOT_DIR / "pages").glob("*.py"))
    files += [p for p in (config.ROOT_DIR / "tests").glob("*.py") if p.name != "test_suite_gaps.py"]

    found = [p.name for p in files if p.exists() and pattern.search(p.read_text(encoding="utf-8"))]
    assert found == []


def test_gitignore_protects_the_environment_secrets_and_raw_data():
    lines = {line.strip() for line in (config.ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for required in (".venv/", ".env", ".streamlit/secrets.toml", "data/raw/*"):
        assert required in lines, required


def test_requirements_file_is_plain_text_and_lists_the_libraries():
    raw = (config.ROOT_DIR / "requirements.txt").read_bytes()
    assert not raw.startswith((b"\xff\xfe", b"\xfe\xff")) and b"\x00" not in raw  # not UTF-16

    names = {
        line.split("==")[0].strip().lower()
        for line in raw.decode("utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    for library in ("pandas", "numpy", "scikit-learn", "joblib", "streamlit", "plotly", "matplotlib", "pytest"):
        assert library in names, library