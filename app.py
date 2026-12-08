"""Streamlit interface for the Data Cleaning Agent."""

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.quality_report import build_quality_report, compare_reports

load_dotenv()

OUTLIER_LABELS = {"flag": "Flag them (new _outlier column)", "cap": "Cap them at the IQR fences",
                  "drop": "Drop their rows"}


@st.cache_data
def quality_report(df: pd.DataFrame) -> dict:
    return build_quality_report(df)


def summary(report: dict) -> dict:
    """The headline numbers shown before and after; all measured by pandas."""
    rows, cols = report["shape"]
    missing = sum(c["missing_count"] for c in report["columns"].values())
    d = report["duplicates"]
    return {
        "Rows": rows,
        "Columns": cols,
        "Missing cells": missing,
        "Duplicate rows": d["exact"] + d["near"],
        "Issues": len(report["issues"]),
    }


def show_metrics(after: dict, before: dict = None):
    for col, (label, value) in zip(st.columns(len(after)), after.items()):
        if before is None:
            col.metric(label, value)
        else:
            # fewer missing cells, duplicates and issues is good; rows and columns are neutral
            neutral = label in ("Rows", "Columns")
            col.metric(label, value, delta=value - before[label],
                       delta_color="off" if neutral else "inverse")


def issues_table(report: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Severity": i["severity"], "Column": i["column"] or "(rows)", "Issue": i["message"]}
         for i in report["issues"]],
        columns=["Severity", "Column", "Issue"],
    )


st.title("🧹 Data Cleaning Agent")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df_raw = pd.read_csv(uploaded_file)
    before = quality_report(df_raw)

    # A new file clears the results of the previous one
    file_key = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("file_key") != file_key:
        st.session_state.file_key = file_key
        st.session_state.result = None

    st.subheader("Before cleaning")
    show_metrics(summary(before))
    with st.expander(f"Issues found ({len(before['issues'])})", expanded=True):
        st.caption("Automated pandas checks. They can miss problems or flag real values.")
        st.dataframe(issues_table(before), hide_index=True, width="stretch")
    with st.expander("Raw data"):
        st.dataframe(df_raw, width="stretch")

    st.subheader("Settings")
    outlier_action = st.selectbox("Outliers", list(OUTLIER_LABELS), format_func=OUTLIER_LABELS.get)
    user_instructions = st.text_area(
        "Extra instructions (optional)",
        placeholder="e.g. Keep the notes column. Salaries above 500,000 are impossible.",
    )

    if st.button("Clean Data", type="primary"):
        with st.spinner("Cleaning..."):
            try:
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # fails here without a key
                agent = LightweightDataCleaningAgent(model=llm, log=True)
                agent.invoke_agent(data_raw=df_raw, user_instructions=user_instructions or None,
                                   outlier_action=outlier_action)
            except Exception as e:  # the LLM call itself failed: no key, no network, rate limit
                st.error(f"Could not reach the language model: {type(e).__name__}: {e}")
                st.stop()
        # Kept in session state so results survive reruns (e.g. clicking Download)
        st.session_state.result = {
            "cleaned": agent.get_data_cleaned(),
            "error": agent.get_error(),
            "steps": agent.get_cleaning_steps(),
            "code": agent.get_data_cleaner_function() or "",
            "retries": agent.response.get("retry_count", 0),
        }

    result = st.session_state.get("result")
    if result:
        if result["cleaned"] is None:
            st.error(f"Cleaning failed after {result['retries']} fixes. Last error: {result['error']}")
            with st.expander("Last generated code"):
                st.code(result["code"], language="python")
            st.stop()

        df_cleaned = result["cleaned"]
        after = quality_report(df_cleaned)
        retries = result["retries"]
        st.success("Done!" + (f" The code needed {retries} fix{'es' if retries > 1 else ''}." if retries else ""))

        st.subheader("Results")
        overview, changed, steps, data, code = st.tabs(
            ["Overview", "What changed", "Agent's steps", "Data", "Code"])

        with overview:
            show_metrics(summary(after), summary(before))
            st.markdown(f"**Issues still found ({len(after['issues'])})**")
            st.dataframe(issues_table(after), hide_index=True, width="stretch")

        with changed:
            st.caption("Measured by comparing the quality report before and after cleaning.")
            changes = compare_reports(before, after)
            st.dataframe(
                pd.DataFrame([{"Column": c["column"] or "(rows)", "Change": c["message"]} for c in changes],
                             columns=["Column", "Change"]),
                hide_index=True, width="stretch")

        with steps:
            st.caption("The agent's own account of its code. The measured changes are under "
                       "**What changed**; where the two disagree, trust that tab.")
            if result["steps"]:
                st.dataframe(pd.DataFrame(result["steps"]), hide_index=True, width="stretch")
            else:
                st.info("The agent returned no steps.")

        with data:
            flags = [c for c in df_cleaned.columns if c.endswith(("_imputed", "_outlier"))]
            st.write(f"{df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns"
                     + (f" · flag columns: {', '.join(flags)}" if flags else ""))
            st.dataframe(df_cleaned, width="stretch")
            st.download_button(
                "Download Cleaned Data",
                data=df_cleaned.to_csv(index=False),
                file_name="cleaned_data.csv",
                mime="text/csv",
            )

        with code:
            st.caption("The function that produced this data"
                       + (f", after {retries} fix{'es' if retries > 1 else ''}." if retries else "."))
            st.code(result["code"], language="python")
