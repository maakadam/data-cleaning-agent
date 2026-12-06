"""Generated code that fails must reach the retry loop, never crash the graph.

Uses a fake LLM that returns canned answers, so no API key and no tokens.
"""

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import check_code_safety, execute_agent_code

GOOD = """
def data_cleaner(data_raw):
    import pandas as pd
    return data_raw.drop_duplicates()
"""
SYNTAX_ERROR = """
def data_cleaner(data_raw)
    return data_raw
"""
BLOCKED_IMPORT = """
def data_cleaner(data_raw):
    import os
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


def run(state_code, df, timeout=5):
    return execute_agent_code(
        state={"data_raw": df.to_dict(), "code": state_code},
        data_key="data_raw", code_snippet_key="code", result_key="result",
        error_key="error", agent_function_name="data_cleaner", timeout=timeout,
    )


# ---------------------------------------------------------------- the scan

@pytest.mark.parametrize("code, expected", [
    ("import os", "Import of 'os'"),
    ("from subprocess import run", "Import of 'subprocess'"),
    ("import pandas.io.parquet\nimport shutil", "Import of 'shutil'"),
    ("open('x.txt')", "'open'"),
    ("eval('1+1')", "'eval'"),
    ("__import__('os')", "'__import__'"),
    ("getattr(x, 'y')", "'getattr'"),
    ("().__class__.__bases__", "Access to '__"),
    ("pd.read_csv('secrets.csv')", "'read_csv'"),
    ("df.to_csv('out.csv')", "'to_csv'"),
    ("np.save('x', a)", "'save'"),
    ("def f(:\n  pass", "SyntaxError"),
])
def test_scan_blocks(code, expected):
    assert expected in check_code_safety(code)


def test_scan_allows_normal_cleaning_code():
    code = """
def data_cleaner(data_raw):
    import pandas as pd
    import numpy as np
    import re
    from datetime import datetime
    df = data_raw.copy()
    df["salary"] = pd.to_numeric(df["salary"].str.replace(r"[$,]", "", regex=True))
    df["hire_date"] = pd.to_datetime(df["hire_date"], format="mixed")
    df = df.to_dict()
    return pd.DataFrame(df)
"""
    assert check_code_safety(code) is None


# ---------------------------------------------------------------- execution

def test_good_code_returns_data(df):
    out = run(GOOD, df)
    assert out["error"] is None
    assert pd.DataFrame(out["result"]).shape == (2, 2)


@pytest.mark.parametrize("code, expected", [
    (SYNTAX_ERROR, "SyntaxError"),
    (BLOCKED_IMPORT, "Import of 'os'"),
    (RUNTIME_ERROR, "KeyError"),
    ("def other_name(data_raw):\n    return data_raw", "not found"),
    ("def data_cleaner(data_raw):\n    return 42", "returned int"),
])
def test_failures_come_back_as_errors_not_exceptions(df, code, expected):
    out = run(code, df)
    assert out["result"] is None
    assert expected in out["error"]


def test_runtime_error_points_at_the_line(df):
    out = run(RUNTIME_ERROR, df)
    assert "line 4" in out["error"]
    assert "no_such_column" in out["error"]


def test_timeout(df):
    slow = "def data_cleaner(data_raw):\n    for i in range(30_000_000):\n        pass\n    return data_raw"
    out = run(slow, df, timeout=0.2)
    assert out["result"] is None
    assert "TimeoutError" in out["error"]


# ---------------------------------------------------------------- the graph

def test_syntax_error_is_retried_and_fixed(df):
    agent, retries = agent_with(SYNTAX_ERROR, GOOD)
    agent.invoke_agent(df, max_retries=retries)
    assert agent.get_error() is None
    assert agent.get_retry_count() == 1
    assert agent.get_data_cleaned().shape == (2, 2)


def test_blocked_import_is_retried_and_fixed(df):
    agent, retries = agent_with(BLOCKED_IMPORT, GOOD)
    agent.invoke_agent(df, max_retries=retries)
    assert agent.get_error() is None
    assert agent.get_data_cleaned().shape == (2, 2)


def test_all_attempts_fail_gives_none_and_the_error(df):
    agent, _ = agent_with(RUNTIME_ERROR)  # the fake LLM keeps answering with broken code
    agent.invoke_agent(df, max_retries=2)
    assert agent.get_data_cleaned() is None
    assert "KeyError" in agent.get_error()
    assert agent.get_retry_count() == 2
