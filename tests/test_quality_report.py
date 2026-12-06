"""The quality report must find every issue planted in data/messy_data.csv."""

import json
from pathlib import Path

import pandas as pd
import pytest

from data_cleaning_agent.quality_report import (
    build_quality_report,
    compare_reports,
    format_report_for_prompt,
)

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def messy():
    return pd.read_csv(DATA / "messy_data.csv")


@pytest.fixture(scope="module")
def report(messy):
    return build_quality_report(messy)


def kinds(report, column):
    return {i["kind"] for i in report["issues"] if i["column"] == column}


def test_report_is_json_friendly(report):
    json.dumps(report)


def test_shape_and_duplicates(report):
    assert report["shape"] == [84, 12]
    d = report["duplicates"]
    assert d["exact"] == 2
    assert d["near"] == 2
    assert d["id_column"] == "employee_id"
    assert d["duplicate_ids"] == 4


def test_sparse_columns_over_limit(report):
    cols = report["columns"]
    assert cols["bonus"]["missing_pct"] == 50.0
    assert "sparse_column" in kinds(report, "bonus")
    assert "sparse_column" in kinds(report, "notes")
    # 20% missing: impute, don't drop
    assert "sparse_column" not in kinds(report, "performance_score")
    assert "missing_values" in kinds(report, "performance_score")


def test_placeholders_count_as_missing(report):
    city = report["columns"]["city"]
    assert city["placeholder_count"] == 2
    assert city["missing_count"] == 2
    assert "placeholder_missing" in kinds(report, "city")


def test_types_stored_as_text(report):
    cols = report["columns"]
    assert cols["salary"]["inferred_type"] == "numeric_text"
    assert cols["salary"]["format_variants"]["count"] >= 3
    assert cols["hire_date"]["inferred_type"] == "datetime_text"
    assert cols["hire_date"]["format_variants"]["count"] == 3
    assert cols["is_remote"]["inferred_type"] == "boolean_text"
    assert cols["name"]["inferred_type"] == "text"
    assert cols["department"]["inferred_type"] == "text"


def test_spelling_variants_and_whitespace(report):
    dept = report["columns"]["department"]
    groups = dept["text"]["variant_groups"]
    sales = next(g for g in groups if "Sales" in g)
    assert {"sales", " Sales ", "SALES"} <= set(sales)
    assert any({"IT", "I.T.", "it"} <= set(g) for g in groups)
    # synonyms can't be matched by spelling; they surface as values seen once
    assert {"Human Resources", "Mktg"} <= set(dept["rare_values"])
    assert report["columns"]["name"]["text"]["whitespace"] >= 2
    assert report["columns"]["city"]["text"]["whitespace"] >= 4


def test_impossible_values_from_builtin_rules(report):
    cols = report["columns"]
    assert sorted(cols["age"]["rule_violations"]["examples"]) == [-4.0, 212.0]
    # experience 55 > age - 14 is a cross-column rule left to the user; only -2 is built in
    assert cols["experience_years"]["rule_violations"]["examples"] == [-2.0]
    assert cols["salary"]["rule_violations"]["count"] == 0


def test_outliers(report):
    cols = report["columns"]
    assert {950000.0, 1200.0} <= set(cols["salary"]["outliers"]["examples"])
    assert 48.0 in cols["performance_score"]["outliers"]["examples"]


def test_every_column_has_the_same_keys(report):
    keys = [set(c) for c in report["columns"].values()]
    assert all(k == keys[0] for k in keys)


def test_dates_as_text_matter_more_in_several_formats(report):
    severity = {i["kind"]: i["severity"] for i in report["issues"] if i["column"] == "hire_date"}
    assert severity["stored_as_text"] == "medium"  # 3 formats
    one_format = build_quality_report(pd.DataFrame({"d": ["2021-01-05", "2022-03-14", "2023-07-30"]}))
    assert [i["severity"] for i in one_format["issues"] if i["kind"] == "stored_as_text"] == ["low"]


def test_same_report_every_time(messy, report):
    assert build_quality_report(messy) == report


def test_prompt_text_is_compact_and_complete(report):
    text = format_report_for_prompt(report)
    assert len(text) < 4000
    for needle in ("84 rows x 12 columns", "bonus", "numeric (as text)", "datetime (as text)",
                   "boolean (as text)", "age between 0 and 120", "placeholder"):
        assert needle in text
    # findings are hints for the model, not orders: no severity labels
    for label in ("high", "medium", "low", "SERIOUS"):
        assert label not in text


def test_sample_data_baseline():
    report = build_quality_report(pd.read_csv(DATA / "sample_data.csv"))
    assert report["shape"] == [96, 7]
    assert report["duplicates"]["exact"] == 1
    assert "sparse_column" in kinds(report, "employee_id")


def clean_by_hand(df: pd.DataFrame) -> pd.DataFrame:
    """A deterministic cleaning of messy_data.csv, standing in for the agent's code."""
    df = df.copy()
    df = df.drop(columns=["bonus", "notes"])
    for col in ("name", "department", "city"):
        df[col] = df[col].str.strip()
    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title().replace({"Unknown": None, "-": None})
    df["department"] = df["department"].str.lower().replace(
        {"sales": "Sales", "it": "IT", "i.t.": "IT", "hr": "HR", "human resources": "HR",
         "marketing": "Marketing", "mktg": "Marketing", "finance": "Finance"})
    df["salary"] = pd.to_numeric(df["salary"].str.replace(r"[\$,]", "", regex=True))
    df["hire_date"] = pd.to_datetime(df["hire_date"], format="mixed")
    df["is_remote"] = df["is_remote"].astype(str).str.lower().isin(["yes", "y", "true", "1"])
    df.loc[~df["age"].between(0, 120), "age"] = None
    df.loc[df["experience_years"] < 0, "experience_years"] = None
    df = df.drop_duplicates()
    return df


def test_compare_reports_lists_what_changed(messy, report):
    after = build_quality_report(clean_by_hand(messy))
    changes = compare_reports(report, after)
    by = {(c["column"], c["kind"]): c["message"] for c in changes}

    assert after["shape"] == [80, 10]
    assert ("bonus", "dropped") in by and ("notes", "dropped") in by
    assert by[(None, "rows")] == "rows 84 -> 80"
    assert "numeric_text" in by[("salary", "type")]
    assert "datetime64" in by[("hire_date", "type")]
    assert "bool" in by[("is_remote", "type")]
    assert by[("department", "distinct")] == "distinct values 14 -> 5"
    assert ("age", "impossible_values") in by
    assert ("city", "whitespace") in by


def test_no_changes_when_nothing_changed(report):
    assert compare_reports(report, report) == []
