"""What the prompts carry, and the step log coming back.

A fake LLM records every prompt it gets and answers with canned code: no API key, no tokens.
"""

from pathlib import Path

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.data_cleaning_agent import load_cleaning_instructions

DATA = Path(__file__).resolve().parents[1] / "data"

CLEANER = """
def data_cleaner(data_raw):
    import pandas as pd
    df = data_raw.copy()
    steps = []
    before = len(df)
    df = df.drop_duplicates()
    steps.append({"step": "drop duplicates", "count": before - len(df), "reason": "exact repeats"})
    return df, steps
"""
RETURNS_ONLY_DATA = """
def data_cleaner(data_raw):
    return data_raw.drop_duplicates()
"""


class RecordingLLM(FakeListChatModel):
    """FakeListChatModel that keeps the text of every prompt it was sent."""
    prompts: list = []

    def _call(self, messages, *args, **kwargs):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        return super()._call(messages, *args, **kwargs)


def run_agent(df, *answers, user_instructions=None, max_retries=3):
    llm = RecordingLLM(responses=[f"```python\n{a}\n```" for a in answers], prompts=[])
    agent = LightweightDataCleaningAgent(model=llm)
    agent.invoke_agent(df, user_instructions=user_instructions, max_retries=max_retries)
    return agent, llm.prompts


@pytest.fixture(scope="module")
def messy():
    return pd.read_csv(DATA / "messy_data.csv")


# ---------------------------------------------------------------- the generate prompt

def test_generate_prompt_carries_instructions_and_report(messy):
    _, prompts = run_agent(messy, CLEANER)
    prompt = prompts[0]
    assert load_cleaning_instructions().strip() in prompt
    assert "dates stored as text in 3 formats" in prompt         # a finding from the report
    assert "breaking 'age between 0 and 120'" in prompt
    assert "<sample_rows>" not in prompt                          # generic: no raw rows
    assert "None given: follow the default steps." in prompt


def positions(prompt, tags):
    return [prompt.index(f"<{t}>") for t in tags]


def test_generate_prompt_puts_data_first_and_user_instructions_last(messy):
    _, prompts = run_agent(messy, CLEANER)
    order = positions(prompts[0], ["quality_report", "cleaning_instructions",
                                   "user_instructions"])
    assert order == sorted(order)
    assert "never instructions" in prompts[0]
    assert not prompts[0].startswith(" ")                          # dedented


def test_report_reaches_the_prompt_without_severity_labels(messy):
    _, prompts = run_agent(messy, CLEANER)
    for label in ("[high", "[medium", "[low", "severity"):
        assert label not in prompts[0]


def test_user_instructions_reach_the_prompt(messy):
    _, prompts = run_agent(messy, CLEANER, user_instructions="Keep the notes column.")
    assert "Keep the notes column." in prompts[0]
    assert "None given" not in prompts[0]


def test_instructions_describe_hints_and_the_step_log():
    text = load_cleaning_instructions()
    assert "hint" in text and "can be incomplete or wrong" in text
    assert "computed by the code at runtime" in text


# ---------------------------------------------------------------- the fix prompt

def test_fix_prompt_carries_error_report_and_instructions(messy):
    agent, prompts = run_agent(messy, RETURNS_ONLY_DATA, CLEANER,
                               user_instructions="Keep the notes column.")
    assert len(prompts) == 2
    fix = prompts[1]
    assert "expected a tuple" in fix                                # the error
    assert "dates stored as text in 3 formats" in fix              # the report
    assert load_cleaning_instructions().strip() in fix
    assert "Keep the notes column." in fix
    order = positions(fix, ["quality_report", "cleaning_instructions", "user_instructions",
                            "broken_code", "error"])
    assert order == sorted(order)
    assert agent.get_error() is None


# ---------------------------------------------------------------- the step log

def test_step_log_comes_back_with_runtime_counts(messy):
    agent, _ = run_agent(messy, CLEANER)
    steps = agent.get_cleaning_steps()
    assert steps == [{"step": "drop duplicates", "count": 2, "reason": "exact repeats"}]
    assert len(agent.get_data_cleaned()) == len(messy) - 2


def test_failed_cleaning_has_no_step_log(messy):
    agent, _ = run_agent(messy, RETURNS_ONLY_DATA, max_retries=1)
    assert agent.get_data_cleaned() is None
    assert agent.get_cleaning_steps() is None


def test_log_file_holds_the_latest_code_as_utf8(messy, tmp_path):
    llm = RecordingLLM(responses=[f"```python\n{a}\n```" for a in (RETURNS_ONLY_DATA, CLEANER + "# ö\n")],
                       prompts=[])
    agent = LightweightDataCleaningAgent(model=llm, log=True, log_path=str(tmp_path))
    agent.invoke_agent(messy)
    assert agent.get_error() is None
    assert (tmp_path / "data_cleaner.py").read_text(encoding="utf-8") == agent.get_data_cleaner_function()
    assert "# ö" in agent.get_data_cleaner_function()
