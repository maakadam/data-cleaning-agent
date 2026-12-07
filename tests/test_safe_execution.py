"""Generated code that fails must reach the retry loop, never crash the graph.

Uses a fake LLM that returns canned answers, so no API key and no tokens.
"""

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import execute_agent_code

GOOD = """
def data_cleaner(data_raw):
    import pandas as pd
    df = data_raw.drop_duplicates()
    return df, [{"step": "drop duplicates", "count": len(data_raw) - len(df), "reason": "repeats"}]
"""
SYNTAX_ERROR = """
def data_cleaner(data_raw)
    return data_raw
"""
RUNTIME_ERROR = """
def data_cleaner(data_raw):
    import pandas as pd
    return data_raw["no_such_column"]
"""


def fenced(code):
    return f"```python\n{code}\n```"


def agent_with(*answers, max_retries=3):
    """An agent whose LLM gives these answers in order (first: generate, then: fixes)."""
    llm = FakeListChatModel(responses=[fenced(a) for a in answers])
    return LightweightDataCleaningAgent(model=llm), max_retries


@pytest.fixture
def df():
    return pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})


def run(state_code, df):
    return execute_agent_code(
        state={"data_raw": df.to_dict(), "code": state_code},
        data_key="data_raw", code_snippet_key="code", result_key="result",
        error_key="error", agent_function_name="data_cleaner", steps_key="steps",
    )


# ---------------------------------------------------------------- execution

def test_good_code_returns_data(df):
    out = run(GOOD, df)
    assert out["error"] is None
    assert pd.DataFrame(out["result"]).shape == (2, 2)


@pytest.mark.parametrize("code, expected", [
    (SYNTAX_ERROR, "SyntaxError"),
    (RUNTIME_ERROR, "KeyError"),
    ("def other_name(data_raw):\n    return data_raw", "not found"),
    ("def data_cleaner(data_raw):\n    return 42", "returned int"),
    ("def data_cleaner(data_raw):\n    return data_raw", "expected a tuple"),
    ("def data_cleaner(data_raw):\n    return data_raw, 'dropped'", "steps as str"),
    ("def data_cleaner(data_raw):\n    return 42, []", "returned int, expected a pandas"),
])
def test_failures_come_back_as_errors_not_exceptions(df, code, expected):
    out = run(code, df)
    assert out["result"] is None
    assert expected in out["error"]


def test_error_names_the_failing_line(df):
    # The real failure from the app: a sparse column is dropped, then cleaned anyway
    code = ("def data_cleaner(data_raw):\n"
            "    df = data_raw.drop(columns=['b'])\n"
            "    df['b'] = df['b'].str.strip()\n"
            "    return df, []")
    assert "Failing line 3: df['b'] = df['b'].str.strip()" in run(code, df)["error"]


# ---------------------------------------------------------------- the graph

def test_syntax_error_is_retried_and_fixed(df):
    agent, retries = agent_with(SYNTAX_ERROR, GOOD)
    agent.invoke_agent(df, max_retries=retries)
    assert agent.get_error() is None
    assert agent.response["retry_count"] == 1
    assert agent.get_data_cleaned().shape == (2, 2)


def test_runtime_error_is_retried_and_fixed(df):
    agent, retries = agent_with(RUNTIME_ERROR, GOOD)
    agent.invoke_agent(df, max_retries=retries)
    assert agent.get_error() is None
    assert agent.get_data_cleaned().shape == (2, 2)


def test_all_attempts_fail_gives_none_and_the_error(df):
    agent, _ = agent_with(RUNTIME_ERROR)  # the fake LLM keeps answering with broken code
    agent.invoke_agent(df, max_retries=2)
    assert agent.get_data_cleaned() is None
    assert "KeyError" in agent.get_error()
    assert agent.response["retry_count"] == 2
