"""Tests for src/testcases.py (module M19): the 24-case table must be complete, honest and safe to rewrite."""

import json
from collections import Counter

import pandas as pd
import pytest

from src import config, testcases
from src.testcases import FAIL, NOT_RUN, PASS, PENDING, Case, CaseResult

ALL_ARTIFACTS = [
    config.VECTORIZER_PATH, config.LOGREG_PATH, config.TEST_DATA_PATH,
    config.METRICS_PATH, config.SAMPLE_DATA_PATH,
]


def make_result(**changes) -> CaseResult:
    base = dict(
        tc="TC99", area="Demo", input="in", expected="out", module="M00", actual="out", status=PASS,
    )
    base.update(changes)
    return CaseResult(**base)


def test_all_24_cases_are_defined_in_order_with_text():
    assert [c.tc for c in testcases.CASES] == [f"TC{i:02d}" for i in range(1, 25)]
    for case in testcases.CASES:
        assert case.area and case.input and case.expected and case.module
        assert callable(case.check)
    assert [c.tc for c in testcases.CASES if c.manual] == ["TC24"]


def test_get_case_and_unknown_case():
    assert testcases.get_case("TC14").area == "Hashtags"
    with pytest.raises(KeyError):
        testcases.get_case("TC99")


@pytest.fixture(scope="module")
def results():
    return testcases.run_all()


def test_no_case_fails(results):
    failed = [f"{r.tc}: {r.actual}" for r in results if r.status == FAIL]
    assert failed == []


def test_only_the_manual_case_may_be_pending(results):
    assert [r.tc for r in results if r.status == PENDING] in ([], ["TC24"])


@pytest.mark.skipif(not all(p.exists() for p in ALL_ARTIFACTS), reason="run python -m src.train and src.trends first")
def test_every_automatic_case_passes_when_the_files_exist(results):
    statuses = {r.tc: r.status for r in results}
    assert NOT_RUN not in statuses.values()
    assert all(statuses[f"TC{i:02d}"] == PASS for i in range(1, 24))


def test_a_missing_file_gives_not_run_and_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VECTORIZER_PATH", tmp_path / "missing.joblib")
    result = testcases.run_case(testcases.get_case("TC11"))
    assert result.status == NOT_RUN
    assert "missing.joblib" in result.actual


def test_a_failing_check_and_a_crashing_check_are_reported():
    failing = Case("TC90", "Demo", "i", "e", "M00", lambda: (False, "got something else"))
    crashing = Case("TC91", "Demo", "i", "e", "M00", lambda: 1 / 0)
    assert testcases.run_case(failing).status == FAIL
    assert testcases.run_case(failing).actual == "got something else"

    crashed = testcases.run_case(crashing)
    assert crashed.status == FAIL
    assert "ZeroDivisionError" in crashed.actual


def test_manual_case_is_pending_without_a_recorded_result(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MANUAL_RESULTS_PATH", tmp_path / "none.json")
    result = testcases.run_case(testcases.get_case("TC24"))
    assert result.status == PENDING
    assert "Day 5 Hour 4" in result.actual


def test_manual_result_is_read_from_the_json_file(monkeypatch, tmp_path):
    path = tmp_path / "manual.json"
    monkeypatch.setattr(config, "MANUAL_RESULTS_PATH", path)

    path.write_text(json.dumps({"TC24": {"status": "pass", "actual": "Fresh venv worked"}}), encoding="utf-8")
    result = testcases.run_case(testcases.get_case("TC24"))
    assert (result.status, result.actual) == (PASS, "Fresh venv worked")

    path.write_text(json.dumps({"TC24": {"status": "maybe"}}), encoding="utf-8")
    assert testcases.run_case(testcases.get_case("TC24")).status == PENDING

    path.write_text("not json", encoding="utf-8")
    assert testcases.run_case(testcases.get_case("TC24")).status == PENDING


def test_markdown_table_escapes_pipes_and_shortens_long_cells():
    table = testcases.markdown_table([make_result(actual="a | b", input="x" * 500)])
    lines = table.splitlines()
    assert len(lines) == 3  # header, separator, one row
    assert lines[2].count("|") == lines[0].count("|")  # a pipe inside a cell cannot add a column
    assert "a / b" in lines[2]
    assert "..." in lines[2]
    assert len(lines[2]) < 600


def test_write_outputs_replaces_its_section_and_keeps_other_notes(tmp_path):
    notes, csv_file = tmp_path / "notes.md", tmp_path / "table.csv"
    notes.write_text("# Notes\n\nhand written line\n", encoding="utf-8")

    testcases.write_outputs([make_result()], notes, csv_file, test_count=123)
    first = notes.read_text(encoding="utf-8")
    assert "hand written line" in first
    assert first.count(testcases.SECTION_TITLE) == 1
    assert "123" in first and "1 PASS" in first

    with notes.open("a", encoding="utf-8") as handle:
        handle.write("\n### Written later\nkeep me\n")

    testcases.write_outputs([make_result(status=FAIL, actual="changed")], notes, csv_file)
    second = notes.read_text(encoding="utf-8")
    assert second.count(testcases.SECTION_TITLE) == 1
    assert second.count(testcases.SECTION_END) == 1
    assert "keep me" in second and "hand written line" in second
    assert "1 FAIL" in second and "1 PASS" not in second


def test_write_outputs_creates_the_csv_copy(tmp_path):
    csv_file = tmp_path / "docs" / "table.csv"
    testcases.write_outputs([make_result(), make_result(tc="TC98", status=PENDING)], tmp_path / "n.md", csv_file)

    table = pd.read_csv(csv_file, encoding="utf-8-sig")
    assert table.columns.tolist() == ["tc", "area", "module", "input", "expected", "actual", "status"]
    assert Counter(table["status"]) == {PASS: 1, PENDING: 1}


def test_test_counter_reads_the_pytest_summary(monkeypatch):
    class Done:
        stdout = "tests/test_a.py::test_x\n\n187 tests collected in 1.20s\n"

    monkeypatch.setattr(testcases.subprocess, "run", lambda *args, **kwargs: Done())
    assert testcases.count_collected_tests() == 187

    def broken(*args, **kwargs):
        raise OSError("no python")

    monkeypatch.setattr(testcases.subprocess, "run", broken)
    assert testcases.count_collected_tests() is None