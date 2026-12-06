# Utility functions for lightweight data cleaning agent

from __future__ import annotations  # `str | None` hints on Python 3.9

import ast
import concurrent.futures
import logging
import re
import traceback

import pandas as pd
from langchain_core.output_parsers import BaseOutputParser

logger = logging.getLogger(__name__)

# What generated cleaning code may use. This blocks accidents and casual abuse, not a
# determined attacker; it is enough for a local demo where only the user uploads files.
ALLOWED_MODULES = {"pandas", "numpy", "re", "datetime", "math", "string", "collections", "statistics"}
BLOCKED_NAMES = {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars",
                 "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "__builtins__"}
# pandas/numpy calls that read or write files
BLOCKED_ATTRIBUTE = re.compile(
    r"^(read_\w+|to_(csv|excel|parquet|pickle|json|sql|hdf|feather|html|clipboard|stata|orc|xml)"
    r"|load|loadtxt|save|savez|savetxt|fromfile|tofile|genfromtxt)$"
)
GENERATED_FILENAME = "<generated_code>"
DEFAULT_TIMEOUT_SECONDS = 30


def check_code_safety(code: str) -> str | None:
    """Return why the code must not run, or None if it passes the scan."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno}: `{(e.text or '').strip()}`)"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] not in ALLOWED_MODULES:
                    return (f"Import of '{name}' is not allowed (line {node.lineno}). "
                            f"Allowed modules: {', '.join(sorted(ALLOWED_MODULES))}.")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"Use of '{node.id}' is not allowed (line {node.lineno})."
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return f"Access to '{node.attr}' is not allowed (line {node.lineno})."
            if BLOCKED_ATTRIBUTE.match(node.attr):
                return f"'{node.attr}' reads or writes files, which is not allowed (line {node.lineno})."
    return None


def _describe_error(e: Exception, code: str) -> str:
    """'KeyError: 'salry' (line 7: `df['salry']`)', pointing at the generated code's line."""
    message = f"{type(e).__name__}: {e}"
    frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == GENERATED_FILENAME]
    if frames:
        lineno = frames[-1].lineno
        lines = code.splitlines()
        source = lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""
        message += f" (line {lineno}: `{source}`)"
    return message


class PythonOutputParser(BaseOutputParser):
    """Extract Python code from LLM responses."""
    
    def parse(self, text: str):
        """Extract code from ```python``` blocks or return text as-is."""
        python_code_match = re.search(r'```python(.*?)```', text, re.DOTALL)
        if python_code_match:
            return python_code_match.group(1).strip()
        return text


def get_dataframe_summary(df: pd.DataFrame) -> str:
    """
    Generate a simple summary of a DataFrame for the LLM.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to summarize.
    
    Returns
    -------
    str
        A text summary of the DataFrame.
    """
    missing_stats = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    missing_summary = "\n".join([f"{col}: {val:.2f}%" for col, val in missing_stats.items()])
    
    column_types = "\n".join([f"{col}: {dtype}" for col, dtype in df.dtypes.items()])
    
    summary = f"""
        Dataset Summary:
        ----------------
        Column Data Types:
        {column_types}

        Missing Value Percentage:
        {missing_summary}"""

    return summary.strip()


def execute_agent_code(state, data_key, code_snippet_key, result_key, error_key, agent_function_name,
                       timeout=DEFAULT_TIMEOUT_SECONDS):
    """
    Execute the generated agent code on the data.

    Every failure (a syntax error, a blocked import, an exception, a timeout, a missing
    function, a result that is not a DataFrame) comes back as an error message in
    error_key, never as an exception, so the graph can route it to the fix step.

    Parameters
    ----------
    state : dict
        The current state containing data and code.
    data_key : str
        Key in state where the input data is stored.
    code_snippet_key : str
        Key in state where the generated code is stored.
    result_key : str
        Key to store the result in.
    error_key : str
        Key to store any error message in.
    agent_function_name : str
        Name of the function to execute from the generated code.
    timeout : float, default=30
        Seconds the code may run. The code runs in a thread, which Python cannot stop:
        after a timeout the run is reported as failed, but a runaway loop keeps running
        in the background until the app restarts. Accepted for a local demo.

    Returns
    -------
    dict
        Dictionary with result and error keys.
    """
    logger.info("Executing agent code")

    agent_code = state.get(code_snippet_key) or ""
    df = pd.DataFrame.from_dict(state.get(data_key))

    def fail(message):
        logger.error(f"Execution failed: {message}")
        return {result_key: None, error_key: message}

    unsafe = check_code_safety(agent_code)
    if unsafe:
        return fail(unsafe)

    def run():
        namespace = {}
        exec(compile(agent_code, GENERATED_FILENAME, "exec"), namespace)
        agent_function = namespace.get(agent_function_name)
        if not callable(agent_function):
            raise NameError(f"Function '{agent_function_name}' not found in generated code.")
        return agent_function(df)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(run)
    try:
        result = future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        return fail(f"TimeoutError: the code ran longer than {timeout:g} seconds.")
    except Exception as e:
        return fail(_describe_error(e, agent_code))
    finally:
        executor.shutdown(wait=False)  # never wait for a runaway thread

    if not isinstance(result, pd.DataFrame):
        return fail(f"TypeError: {agent_function_name}() returned {type(result).__name__}, expected a pandas DataFrame.")
    return {result_key: result.to_dict(), error_key: None}


def fix_agent_code(state, code_snippet_key, error_key, llm, prompt_template, function_name, retry_count_key="retry_count"):
    """
    Fix errors in the generated agent code using the LLM.
    
    Parameters
    ----------
    state : dict
        The current state containing code and error information.
    code_snippet_key : str
        Key in state where the broken code is stored.
    error_key : str
        Key in state where the error message is stored.
    llm : LLM
        The language model to use for fixing the code.
    prompt_template : str
        Template for the fix prompt (should have {code_snippet}, {error}, {function_name} placeholders).
    function_name : str
        Name of the function being fixed.
    retry_count_key : str, optional
        Key in state for tracking retry count. Defaults to "retry_count".
    
    Returns
    -------
    dict
        Dictionary with updated code, cleared error, and incremented retry count.
    """
    logger.info("Fixing agent code")
    logger.debug(f"Retry count: {state.get(retry_count_key)}")
    
    code_snippet = state.get(code_snippet_key)
    error_message = state.get(error_key)
    
    # Create the fix prompt
    prompt = prompt_template.format(
        code_snippet=code_snippet,
        error=error_message,
        function_name=function_name,
    )
    
    # Get fixed code from LLM
    response = (llm | PythonOutputParser()).invoke(prompt)
    
    return {
        code_snippet_key: response,
        error_key: None,
        retry_count_key: state.get(retry_count_key) + 1
    }
