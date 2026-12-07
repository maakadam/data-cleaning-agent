"""The three cleaning features: the outlier setting reaches the prompts, and the quality
report can measure each feature on a reference cleaning of messy_data.csv.

The reference cleaning stands in for the agent's code and follows cleaning_instructions.md.
No LLM calls: the prompt tests use a fake model.
"""

from pathlib import Path

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.data_cleaning_agent import OUTLIER_ACTIONS
from data_cleaning_agent.quality_report import build_quality_report, compare_reports

DATA = Path(__file__).resolve().parents[1] / "data"
NUMERIC = ["age", "salary", "experience_years", "performance_score"]

CLEANER = """
def data_cleaner(data_raw):
    return data_raw.copy(), []
"""
BROKEN = """
def data_cleaner(data_raw):
    return data_raw
"""


class RecordingLLM(FakeListChatModel):
    prompts: list = []

    def _call(self, messages, *args, **kwargs):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        return super()._call(messages, *args, **kwargs)


def prompts_for(df, *answers, **invoke):
    llm = RecordingLLM(responses=[f"```python\n{a}\n```" for a in answers], prompts=[])
    LightweightDataCleaningAgent(model=llm).invoke_agent(df, **invoke)
    return llm.prompts


def clean_reference(df: pd.DataFrame, outliers: str = "flag") -> pd.DataFrame:
    """messy_data.csv cleaned the way cleaning_instructions.md describes, step by step."""
    df = df.copy()
    # 1. drop sparse columns
    df = df.drop(columns=["bonus", "notes"])
    # 2. standardize types and text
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
    # 3. impossible values to missing
    df.loc[~df["age"].between(0, 120), "age"] = None
    df.loc[df["experience_years"] < 0, "experience_years"] = None
    # 4. duplicates
    df = df.drop_duplicates()
    # 5. outliers, by IQR on what is left
    for col in NUMERIC:
        q1, q3 = df[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        out = (df[col] < low) | (df[col] > high)
        if not out.any():
            continue
        if outliers == "flag":
            df[f"{col}_outlier"] = out
        elif outliers == "cap":
            df[col] = df[col].clip(low, high)
        else:
            df = df[~out]
    # 6. impute, flagging what gets filled
    for col in df.columns:
        missing = df[col].isna()
        if missing.any():
            df[f"{col}_imputed"] = missing
            fill = df[col].mean() if pd.api.types.is_numeric_dtype(df[col]) else df[col].mode()[0]
            df[col] = df[col].fillna(fill)
    return df


@pytest.fixture(scope="module")
def messy():
    return pd.read_csv(DATA / "messy_data.csv")


@pytest.fixture(scope="module")
def before(messy):
    return build_quality_report(messy)


def after(messy, outliers="flag"):
    return build_quality_report(clean_reference(messy, outliers))


# ---------------------------------------------------------------- the outlier setting

@pytest.mark.parametrize("action", ["flag", "cap", "drop"])
def test_outlier_action_reaches_both_prompts(messy, action):
    generate, fix = prompts_for(messy, BROKEN, CLEANER, outlier_action=action)
    for prompt in (generate, fix):
        assert f"<cleaning_options>\n{OUTLIER_ACTIONS[action]}\n</cleaning_options>" in prompt
        for other in set(OUTLIER_ACTIONS) - {action}:
            assert OUTLIER_ACTIONS[other] not in prompt


def test_outlier_action_defaults_to_flag(messy):
    (generate,) = prompts_for(messy, CLEANER)
    assert OUTLIER_ACTIONS["flag"] in generate


def test_unknown_outlier_action_is_refused(messy):
    agent = LightweightDataCleaningAgent(model=RecordingLLM(responses=["x"], prompts=[]))
    with pytest.raises(ValueError, match="outlier_action"):
        agent.invoke_agent(messy, outlier_action="remove")


def test_instructions_name_all_three_features(messy):
    (generate,) = prompts_for(messy, CLEANER)
    for phrase in ("Standardize types and text", "Impossible values to missing",
                   "Q1 - 1.5 x IQR", "_imputed"):
        assert phrase in generate


# ---------------------------------------------------------------- the report measures each feature

def test_standardization_shows_in_the_report(messy, before):
    changes = {(c["column"], c["kind"]): c["message"] for c in compare_reports(before, after(messy))}
    assert "float64 (numeric)" in changes[("salary", "type")]
    assert "datetime64" in changes[("hire_date", "type")]
    assert "bool" in changes[("is_remote", "type")]
    assert changes[("department", "distinct")] == "distinct values 14 -> 5"
    assert ("name", "spelling_variants") in changes


def test_impossible_values_are_gone_and_flagged(messy, before):
    assert before["columns"]["age"]["rule_violations"]["count"] == 2
    cleaned = clean_reference(messy)
    report = build_quality_report(cleaned)
    assert all(c["rule_violations"]["count"] == 0 for c in report["columns"].values())
    # the 3 missing ages plus the 2 impossible ones were filled, and flagged
    assert cleaned["age_imputed"].sum() == 5
    assert cleaned["age"].notna().all()


def test_imputation_flags_are_added_columns(messy, before):
    changes = compare_reports(before, after(messy))
    added = {c["column"] for c in changes if c["kind"] == "added"}
    assert {"age_imputed", "salary_imputed", "performance_score_imputed"} <= added
    assert all(c["missing_count"] == 0 for c in after(messy)["columns"].values())


def test_flag_keeps_values_and_adds_outlier_columns(messy):
    cleaned = clean_reference(messy, "flag")
    assert cleaned["salary"].max() == 950000            # value kept
    assert cleaned["salary_outlier"].sum() >= 1          # and flagged
    assert len(cleaned) == 80


def test_cap_pulls_values_to_the_fences_and_keeps_rows(messy):
    flagged, capped = clean_reference(messy, "flag"), clean_reference(messy, "cap")
    assert flagged["salary"].max() == 950000
    assert capped["salary"].max() < 110000               # clipped to the upper fence
    assert len(capped) == 80
    # Measured again on the final data the report can still count "outliers": imputing
    # adds mean values, which narrows Q1-Q3 and moves the fences in. The count alone
    # therefore does not show capping; the UI should show min/max next to it.
    assert after(messy, "cap")["columns"]["salary"]["outliers"]["examples"] != [950000.0, 107800.0, 1200.0]


def test_drop_removes_outlier_rows(messy):
    assert after(messy, "drop")["shape"][0] < 80


def test_capping_shows_as_a_range_change(messy, before):
    changes = {(c["column"], c["kind"]): c["message"] for c in compare_reports(before, after(messy, "cap"))}
    assert changes[("salary", "range")] == "range 1,200 to 950,000 -> 4,150 to 100,150"
