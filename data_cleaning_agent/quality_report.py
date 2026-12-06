"""Deterministic data quality report: plain pandas, no LLM.

The same DataFrame always gives the same report. One report feeds three places:
the UI (before and after panels), the prompts (dataset summary for the LLM) and the
validation gate (rule checks on the cleaned data).

    report = build_quality_report(df)        # JSON-friendly dict
    text = format_report_for_prompt(report)  # compact text for the LLM
    changes = compare_reports(before, after) # what cleaning changed
"""

from __future__ import annotations  # `str | None` hints on Python 3.9

import re
import warnings

import numpy as np
import pandas as pd

# Values pandas reads as text but that mean "missing".
PLACEHOLDERS = {"unknown", "-", "n/a", "na", "none", "null", "?", ""}
BOOL_TOKENS = {"yes", "no", "y", "n", "true", "false", "t", "f", "1", "0"}
MISSING_LIMIT = 0.40      # columns missing more than this share should be dropped
IQR_FACTOR = 1.5          # textbook outlier fences
PARSE_SHARE = 0.90        # share of values that must parse to call a text column numeric/date
SAMPLE_SIZE = 500         # values sampled for type inference
MAX_EXAMPLES = 5

# Built-in impossible-value rules, matched on the lowercased column name.
# Anything else (cross-column checks, domain rules) comes from the user's instructions.
RULES = [
    (re.compile(r"(^|_)age($|_)"), 0, 120, "age between 0 and 120"),
    (re.compile(r"experience"), 0, None, "experience not negative"),
    (re.compile(r"salary"), 0, None, "salary not negative"),
    (re.compile(r"price"), 0, None, "price not negative"),
]
ID_NAME = re.compile(r"(^id$|_id$|^id_|\bid\b)", re.IGNORECASE)


# ---------------------------------------------------------------- helpers

def _py(value):
    """Turn numpy and pandas scalars into plain Python, so the report is JSON-friendly."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 4)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _n(count: int, noun: str) -> str:
    """'1 outlier', '3 outliers'."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _missing_mask(s: pd.Series) -> pd.Series:
    """True where a value is NaN or a placeholder token such as 'unknown' or '-'."""
    mask = s.isna()
    if s.dtype == object:
        text = s[~mask].astype(str).str.strip().str.lower()
        mask = mask | s.index.isin(text[text.isin(PLACEHOLDERS)].index)
    return mask


def _parse_numeric_text(s: pd.Series) -> pd.Series:
    """'$44,700' -> 44700.0; values that are not numbers become NaN."""
    cleaned = s.astype(str).str.strip().str.replace(r"[\$€£,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_dates(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s.astype(str).str.strip(), format="mixed", errors="coerce")


def _shape(value: str) -> str:
    """The format of a value: '$44,700' -> '$9,9', '18 Aug 2021' -> '9 a 9'."""
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", str(value).strip()))


def _format_variants(values: pd.Series) -> dict:
    """One example per distinct format, most common first."""
    shapes = values.astype(str).map(_shape)
    examples = {}
    for shape in shapes.value_counts().index:
        examples[shape] = str(values[shapes == shape].iloc[0])
    return {"count": len(examples), "examples": list(examples.values())[:MAX_EXAMPLES]}


def _infer_type(s: pd.Series, values: pd.Series) -> str:
    """What a column holds, as opposed to how it is stored."""
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if values.empty:
        return "empty"
    sample = values.astype(str).str.strip()
    if len(sample) > SAMPLE_SIZE:
        sample = sample.sample(SAMPLE_SIZE, random_state=0)
    lowered = set(sample.str.lower())
    if lowered <= BOOL_TOKENS and not lowered <= {"0", "1"}:
        return "boolean_text"
    if _parse_numeric_text(sample).notna().mean() >= PARSE_SHARE:
        return "numeric_text"
    if _parse_dates(sample).notna().mean() >= PARSE_SHARE:
        return "datetime_text"
    return "text"


def _numeric_stats(x: pd.Series) -> dict:
    x = x.dropna()
    if x.empty:
        return {}
    stats = {"min": _py(x.min()), "median": _py(x.median()), "max": _py(x.max()),
             "outliers": 0, "outlier_examples": []}
    if len(x) >= 8:
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            lower, upper = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
            out = x[(x < lower) | (x > upper)]
            # Most extreme first, measured from the median.
            out = out.reindex((out - x.median()).abs().sort_values(ascending=False).index)
            stats.update(lower_fence=_py(lower), upper_fence=_py(upper), outliers=int(len(out)),
                         outlier_examples=[_py(v) for v in out.head(MAX_EXAMPLES)])
    return stats


def _rule_violations(name: str, x: pd.Series) -> dict | None:
    for pattern, low, high, label in RULES:
        if pattern.search(name.lower()):
            x = x.dropna()
            bad = x[(x < low) | ((x > high) if high is not None else False)]
            return {"rule": label, "count": int(len(bad)),
                    "examples": [_py(v) for v in bad.head(MAX_EXAMPLES)]}
    return None


def _text_issues(values: pd.Series) -> dict:
    """Stray whitespace and spelling variants ('Sales', ' sales ', 'SALES', 'I.T.' vs 'IT')."""
    text = values.astype(str)
    whitespace = int(((text != text.str.strip()) | text.str.contains(r"\s{2,}")).sum())
    key = text.str.lower().str.replace(r"[^0-9a-z]", "", regex=True)
    groups = []
    for _, members in text.groupby(key):
        counts = members.value_counts()
        if len(counts) > 1:
            groups.append({str(k): int(v) for k, v in counts.items()})
    groups.sort(key=lambda g: -sum(g.values()))
    return {"whitespace": whitespace, "variant_groups": groups[:10], "variant_group_count": len(groups)}


def _id_column(df: pd.DataFrame) -> str | None:
    """A column named like an ID whose values are mostly unique."""
    for col in df.columns:
        values = df[col].dropna()
        if ID_NAME.search(str(col)) and len(values) and values.nunique() / len(values) >= 0.9:
            return col
    return None


# ---------------------------------------------------------------- report

def profile_column(s: pd.Series, missing_limit: float = MISSING_LIMIT) -> dict:
    """Everything the report knows about one column."""
    n = len(s)
    mask = _missing_mask(s)
    values = s[~mask]
    placeholders = int(mask.sum() - s.isna().sum())
    inferred = _infer_type(s, values)
    info = {
        "dtype": str(s.dtype),
        "inferred_type": inferred,
        "missing_count": int(mask.sum()),
        "missing_pct": round(mask.mean() * 100, 1) if n else 0.0,
        "placeholder_count": placeholders,
        "unique": int(values.nunique()),
    }

    numeric = None
    if inferred == "numeric":
        numeric = values.astype(float)
    elif inferred == "numeric_text":
        numeric = _parse_numeric_text(values)
        info["format_variants"] = _format_variants(values)
    elif inferred == "datetime_text":
        dates = _parse_dates(values).dropna()
        info["format_variants"] = _format_variants(values)
        if not dates.empty:
            info["date_range"] = [dates.min().date().isoformat(), dates.max().date().isoformat()]
    elif inferred == "datetime":
        if not values.empty:
            info["date_range"] = [values.min().date().isoformat(), values.max().date().isoformat()]
    elif inferred == "boolean_text":
        info["distinct_values"] = sorted(values.astype(str).str.strip().unique().tolist())

    if numeric is not None:
        info["numeric"] = _numeric_stats(numeric)
        rule = _rule_violations(str(s.name), numeric)
        if rule:
            info["rule_violations"] = rule

    if inferred == "text" and not values.empty:
        info["text"] = _text_issues(values)
        categorical = values.nunique() <= 50 and values.nunique() / len(values) <= 0.5
        info["categorical"] = bool(categorical)
        if categorical:
            counts = values.astype(str).value_counts()
            info["top_values"] = {str(k): int(v) for k, v in counts.head(MAX_EXAMPLES).items()}
            in_groups = {v for g in info["text"]["variant_groups"] for v in g}
            rare = [str(v) for v, c in counts.items() if c == 1 and str(v) not in in_groups]
            if len(rare) < len(counts):  # only "rare" if most values repeat
                info["rare_values"] = rare[:10]
    return info


def build_quality_report(df: pd.DataFrame, missing_limit: float = MISSING_LIMIT) -> dict:
    """Profile a DataFrame. Returns a JSON-friendly dict with a flat list of issues."""
    columns = {str(col): profile_column(df[col], missing_limit) for col in df.columns}

    exact = int(df.duplicated().sum())
    normalized = df.apply(lambda s: s.where(s.isna(), s.astype(str).str.strip().str.lower())
                          if s.dtype == object else s)
    near = int(normalized.duplicated().sum()) - exact
    id_col = _id_column(df)
    duplicates = {"exact": exact, "near": near, "id_column": id_col,
                  "duplicate_ids": int(df[id_col].dropna().duplicated().sum()) if id_col else 0}

    report = {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "missing_limit_pct": round(missing_limit * 100, 1),
        "duplicates": duplicates,
        "columns": columns,
    }
    report["issues"] = _issues(report)
    return report


def _issues(report: dict) -> list[dict]:
    """Flat list of problems, most serious first. Each: severity, column, kind, message."""
    issues = []
    limit = report["missing_limit_pct"]

    def add(severity, column, kind, message):
        issues.append({"severity": severity, "column": column, "kind": kind, "message": message})

    d = report["duplicates"]
    if d["exact"]:
        add("high", None, "duplicate_rows", f"{_n(d['exact'], 'exact duplicate row')}")
    if d["near"]:
        add("medium", None, "near_duplicate_rows",
            f"{_n(d['near'], 'row')} duplicating others once case and spacing are ignored")
    if d["duplicate_ids"]:
        add("high", d["id_column"], "duplicate_ids", f"{_n(d['duplicate_ids'], 'repeated value')} in ID column")

    labels = {"numeric_text": "numbers", "datetime_text": "dates", "boolean_text": "true/false values"}
    for col, c in report["columns"].items():
        if c["missing_pct"] > limit:
            add("high", col, "sparse_column", f"{c['missing_pct']}% missing (over the {limit:g}% limit)")
        elif c["missing_count"]:
            add("low", col, "missing_values", f"{c['missing_count']} missing ({c['missing_pct']}%)")
        if c["placeholder_count"]:
            add("medium", col, "placeholder_missing",
                f"{_n(c['placeholder_count'], 'placeholder value')} (like 'unknown' or '-') that mean missing")
        if c["inferred_type"] in labels:
            fmt = c.get("format_variants")
            extra = f" in {fmt['count']} formats" if fmt and fmt["count"] > 1 else ""
            add("medium", col, "stored_as_text", f"{labels[c['inferred_type']]} stored as text{extra}")
        rule = c.get("rule_violations")
        if rule and rule["count"]:
            add("high", col, "impossible_values",
                f"{_n(rule['count'], 'value')} breaking '{rule['rule']}': {rule['examples']}")
        num = c.get("numeric", {})
        if num.get("outliers"):
            add("medium", col, "outliers", f"{_n(num['outliers'], 'outlier')} (IQR): {num['outlier_examples']}")
        text = c.get("text", {})
        if text.get("variant_group_count"):
            add("medium", col, "spelling_variants",
                f"{_n(text['variant_group_count'], 'value')} written several ways, e.g. {list(text['variant_groups'][0])}")
        if text.get("whitespace"):
            add("low", col, "whitespace", f"{_n(text['whitespace'], 'value')} with stray spaces")
        if c.get("rare_values"):
            add("low", col, "rare_values", f"values seen once (possible variants): {c['rare_values']}")

    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(issues, key=lambda i: order[i["severity"]])


# ---------------------------------------------------------------- prompt text

def format_report_for_prompt(report: dict) -> str:
    """Compact text version of the report for the LLM. Examples are capped to keep it short."""
    rows, cols = report["shape"]
    d = report["duplicates"]
    lines = [f"Shape: {rows} rows x {cols} columns",
             f"Duplicates: {d['exact']} exact, {d['near']} near (differ only in case/spacing)"
             + (f", {d['duplicate_ids']} repeated IDs in '{d['id_column']}'" if d["id_column"] else ""),
             "", "Columns:"]
    for col, c in report["columns"].items():
        parts = [f"stored {c['dtype']}"]
        if c["inferred_type"] not in ("numeric", "text", c["dtype"]):
            parts.append(f"holds {c['inferred_type'].replace('_text', ' (as text)')}")
        parts.append(f"missing {c['missing_pct']}%"
                     + (f" incl. {c['placeholder_count']} placeholders" if c["placeholder_count"] else ""))
        if "format_variants" in c and c["format_variants"]["count"] > 1:
            parts.append(f"{c['format_variants']['count']} formats e.g. {c['format_variants']['examples']}")
        if "distinct_values" in c:
            parts.append(f"values {c['distinct_values']}")
        if "date_range" in c:
            parts.append(f"range {c['date_range'][0]} to {c['date_range'][1]}")
        num = c.get("numeric")
        if num:
            parts.append(f"min {num['min']}, median {num['median']}, max {num['max']}")
            if num.get("outliers"):
                parts.append(f"{num['outliers']} outliers e.g. {num['outlier_examples']}")
        rule = c.get("rule_violations")
        if rule and rule["count"]:
            parts.append(f"{rule['count']} break '{rule['rule']}' e.g. {rule['examples']}")
        if "top_values" in c:
            parts.append(f"{c['unique']} distinct, top {list(c['top_values'])}")
        elif c["inferred_type"] == "text":
            parts.append(f"{c['unique']} distinct")
        text = c.get("text", {})
        if text.get("variant_group_count"):
            parts.append(f"variants {text['variant_groups'][:3]}")
        if text.get("whitespace"):
            parts.append(f"{text['whitespace']} with stray spaces")
        if c.get("rare_values"):
            parts.append(f"seen once {c['rare_values']}")
        lines.append(f"- {col}: " + " | ".join(parts))

    high = [i for i in report["issues"] if i["severity"] == "high"]
    if high:
        lines += ["", "Serious issues:"] + [f"- {i['column'] or 'rows'}: {i['message']}" for i in high]
    return "\n".join(lines)


# ---------------------------------------------------------------- before vs after

def compare_reports(before: dict, after: dict) -> list[dict]:
    """What changed between two reports. Each change: column, kind, message."""
    changes = []

    def add(column, kind, message):
        changes.append({"column": column, "kind": kind, "message": message})

    r0, r1 = before["shape"][0], after["shape"][0]
    if r0 != r1:
        add(None, "rows", f"rows {r0} -> {r1} ({r0 - r1} removed)" if r1 < r0 else f"rows {r0} -> {r1}")
    for key, label in (("exact", "exact duplicates"), ("near", "near duplicates"),
                       ("duplicate_ids", "repeated IDs")):
        a, b = before["duplicates"][key], after["duplicates"][key]
        if a != b:
            add(None, key, f"{label} {a} -> {b}")

    cols0, cols1 = before["columns"], after["columns"]
    for col in cols0:
        if col not in cols1:
            add(col, "dropped", f"dropped column (was {cols0[col]['missing_pct']}% missing)")
    for col in cols1:
        if col not in cols0:
            add(col, "added", f"added column ({cols1[col]['dtype']})")

    for col in (c for c in cols0 if c in cols1):
        a, b = cols0[col], cols1[col]
        if a["dtype"] != b["dtype"] or a["inferred_type"] != b["inferred_type"]:
            add(col, "type", f"type {a['dtype']} ({a['inferred_type']}) -> {b['dtype']} ({b['inferred_type']})")
        if a["missing_count"] != b["missing_count"]:
            add(col, "missing", f"missing {a['missing_count']} -> {b['missing_count']}")
        if a["unique"] != b["unique"] and (a.get("categorical") or b.get("categorical")):
            add(col, "distinct", f"distinct values {a['unique']} -> {b['unique']}")
        o0, o1 = a.get("numeric", {}).get("outliers", 0), b.get("numeric", {}).get("outliers", 0)
        if o0 != o1:
            add(col, "outliers", f"outliers {o0} -> {o1}")
        v0 = a.get("rule_violations", {}).get("count", 0)
        v1 = b.get("rule_violations", {}).get("count", 0)
        if v0 != v1:
            add(col, "impossible_values", f"impossible values {v0} -> {v1}")
        t0, t1 = a.get("text", {}), b.get("text", {})
        if t0.get("variant_group_count", 0) != t1.get("variant_group_count", 0):
            add(col, "spelling_variants",
                f"values written several ways {t0.get('variant_group_count', 0)} -> {t1.get('variant_group_count', 0)}")
        if t0.get("whitespace", 0) != t1.get("whitespace", 0):
            add(col, "whitespace", f"stray spaces {t0.get('whitespace', 0)} -> {t1.get('whitespace', 0)}")
    return changes
