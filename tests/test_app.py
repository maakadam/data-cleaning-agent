"""The Streamlit app, run headless with Streamlit's AppTest. No LLM: ChatOpenAI is replaced by a
fake model that returns canned cleaning code, and the file uploader by messy_data.csv."""

import io
from pathlib import Path
from unittest import mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from openai import OpenAIError
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

CLEANER = '''```python
def data_cleaner(data_raw):
    import pandas as pd
    df = data_raw.copy()
    steps = []
    before = len(df)
    df = df.drop_duplicates()
    steps.append({"step": "drop duplicates", "count": before - len(df), "reason": "exact repeats"})
    return df, steps
```'''
BROKEN = "```python\ndef data_cleaner(data_raw):\n    return data_raw\n```"


def upload():
    f = io.BytesIO((ROOT / "data" / "messy_data.csv").read_bytes())
    f.name, f.size = "messy_data.csv", len(f.getvalue())
    return f


def run_app(*answers, click=False, rerun=False, model=None):
    fake = model or (lambda **kwargs: FakeListChatModel(responses=list(answers)))
    with mock.patch("streamlit.file_uploader", side_effect=lambda *a, **k: upload()), \
         mock.patch("langchain_openai.ChatOpenAI", side_effect=fake):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.run()
        if click:
            at.button[0].click().run()
        if rerun:
            at.run()                                           # e.g. after clicking Download
    assert not at.exception, at.exception
    return at


@pytest.fixture(autouse=True)
def in_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the agent writes logs/ under the working directory


def metric(at, label):
    return next(m for m in at.metric if m.label == label)


def test_before_panel_shows_measured_quality():
    at = run_app()
    assert metric(at, "Rows").value == "84"
    assert metric(at, "Duplicate rows").value == "4"           # 2 exact + 2 near
    assert "Issues found" in at.expander[0].label
    assert not at.tabs                                         # no results before cleaning


def test_results_show_deltas_changes_steps_and_code():
    at = run_app(CLEANER, click=True)
    assert at.success[0].value == "Done!"
    assert [t.label for t in at.tabs] == ["Overview", "What changed", "Agent's steps", "Data", "Code"]
    rows = [m for m in at.metric if m.label == "Rows"]
    assert rows[-1].value == "82" and rows[-1].delta == "-2"
    changed = at.tabs[1].dataframe[0].value
    assert "rows 84 -> 82" in changed["Change"].tolist()
    assert at.tabs[2].dataframe[0].value["count"].tolist() == [2]
    assert "drop_duplicates" in at.tabs[4].code[0].value


def test_results_survive_a_rerun():
    at = run_app(CLEANER, click=True, rerun=True)
    assert at.tabs and at.success[0].value == "Done!"


def test_failure_shows_the_error_not_done():
    at = run_app(BROKEN, click=True)                           # fake keeps returning broken code
    assert not at.success
    assert "expected a tuple" in at.error[0].value


def test_missing_key_shows_a_message_not_a_crash():
    def no_key(**kwargs):  # what ChatOpenAI does without OPENAI_API_KEY
        raise OpenAIError("The api_key client option must be set")
    at = run_app(click=True, model=no_key)
    assert "Could not reach the language model" in at.error[0].value
    assert not at.tabs
