"""Deterministic data quality report: plain pandas, no LLM.

The same DataFrame always gives the same report. One report feeds three places:
the UI (before and after panels), the prompts (dataset summary for the LLM) and the
validation gate (rule checks on the cleaned data).

    report = build_quality_report(df)        # JSON-friendly dict
    text = format_report_for_prompt(report)  # compact text for the LLM
    changes = compare_reports(before, after) # what cleaning changed

Every column profile has the same keys, whatever the column's type; keys that do not
apply hold empty values (0, [], None). Readers never need to check whether a key exists.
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
TEXT_TYPE_LABELS = {"numeric_text": "numbers", "datetime_text": "dates", "boolean_text": "true/false values"}


# ---------------------------------------------------------------- helpers

def _py(value):
    """Turn numpy and pandas scalars into plain Python, so the report is JSON-friendly."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 4)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _n(count: int, noun: str) -> str:
    """'1 outlier', '3 outliers'."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _per_distinct(s: pd.Series, func) -> pd.Series:
    """Apply func once per distinct value instead of once per row. NaN stays NaN."""
    mapping = {value: func(value) for value in s.dropna().unique()}
    return s.map(mapping)


def _missing_mask(s: pd.Series) -> pd.Series:
    """True where a value is NaN or a placeholder token such as 'unknown' or '-'."""
    if s.dtype != object:
        return s.isna()
    return s.isna() | _per_distinct(s, lambda v: str(v).strip().lower() in PLACEHOLDERS).eq(True)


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


# ---------------------------------------------------------------- column parts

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


def _format_variants(values: pd.Series) -> dict:
    """How many formats a text column uses, with the most common value of each as example."""
    counts = values.astype(str).value_counts()
    shapes = counts.index.map(_shape)
    totals = counts.groupby(shapes).sum().sort_values(ascending=False, kind="stable")
    examples = [str(counts[shapes == shape].index[0]) for shape in totals.index[:MAX_EXAMPLES]]
    return {"count": len(totals), "examples": examples}


def _numeric_profile(x: pd.Series) -> tuple[dict, dict]:
    """(min/median/max, outliers by IQR fences); outliers most extreme first."""
    x = x.dropna()
    outliers = {"count": 0, "examples": []}
    if x.empty:
        return None, outliers
    stats = {"min": _py(x.min()), "median": _py(x.median()), "max": _py(x.max())}
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    if len(x) >= 8 and iqr > 0:
        lower, upper = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
        out = x[(x < lower) | (x > upper)]
        out = out.reindex((out - x.median()).abs().sort_values(ascending=False).index)
        stats.update(lower_fence=_py(lower), upper_fence=_py(upper))
        outliers = {"count": int(len(out)), "examples": [_py(v) for v in out.head(MAX_EXAMPLES)]}
    return stats, outliers


def _rule_violations(name: str, x: pd.Series) -> dict:
    for pattern, low, high, label in RULES:
        if pattern.search(name.lower()):
            x = x.dropna()
            bad = x[(x < low) | (x > (high if high is not None else np.inf))]
            return {"rule": label, "count": int(len(bad)), "examples": [_py(v) for v in bad.head(MAX_EXAMPLES)]}
    return {"rule": None, "count": 0, "examples": []}


def _text_profile(values: pd.Series) -> dict:
    """Stray spaces, spelling variants ('Sales', ' sales ', 'SALES', 'I.T.' vs 'IT'),
    and for categorical columns the top values and values seen once.
    Works on distinct values with their counts, not on every row."""
    counts = values.astype(str).value_counts()
    distinct = counts.index.to_series()
    stray = (distinct != distinct.str.strip()) | distinct.str.contains(r"\s{2,}")
    key = distinct.str.lower().str.replace(r"[^0-9a-z]", "", regex=True)

    groups = [{str(k): int(v) for k, v in members.items()}
              for _, members in counts.groupby(key.values) if len(members) > 1]
    groups.sort(key=lambda g: -sum(g.values()))

    categorical = len(counts) <= 50 and len(counts) / len(values) <= 0.5
    in_groups = {v for g in groups for v in g}
    rare = [str(v) for v, c in counts.items() if c == 1 and str(v) not in in_groups]
    return {
        "text": {"whitespace": int(counts[stray.values].sum()),
                 "variant_groups": groups[:10], "variant_group_count": len(groups)},
        "categorical": bool(categorical),
        "top_values": {str(k): int(v) for k, v in counts.head(MAX_EXAMPLES).items()} if categorical else {},
        # "rare" only means something when most values repeat
        "rare_values": rare[:10] if categorical and len(rare) < len(counts) else [],
    }


# ---------------------------------------------------------------- report

def profile_column(s: pd.Series) -> dict:
    """Everything the report knows about one column. Same keys for every column."""
    mask = _missing_mask(s)
    values = s[~mask]
    inferred = _infer_type(s, values)
    info = {
        "dtype": str(s.dtype),
        "inferred_type": inferred,
        "missing_count": int(mask.sum()),
        "missing_pct": round(mask.mean() * 100, 1) if len(s) else 0.0,
        "placeholder_count": int(mask.sum() - s.isna().sum()),
        "unique": int(values.nunique()),
        "format_variants": {"count": 0, "examples": []},
        "distinct_values": [],
        "date_range": None,
        "numeric": None,
        "outliers": {"count": 0, "examples": []},
        "rule_violations": {"rule": None, "count": 0, "examples": []},
        "text": {"whitespace": 0, "variant_groups": [], "variant_group_count": 0},
        "categorical": False,
        "top_values": {},
        "rare_values": [],
    }

    if inferred in ("numeric_text", "datetime_text"):
        info["format_variants"] = _format_variants(values)
    if inferred == "boolean_text":
        info["distinct_values"] = sorted(values.astype(str).str.strip().unique().tolist())
    if inferred in ("datetime", "datetime_text") and not values.empty:
        dates = (_parse_dates(values) if inferred == "datetime_text" else values).dropna()
        info["date_range"] = [dates.min().date().isoformat(), dates.max().date().isoformat()]
    if inferred in ("numeric", "numeric_text"):
        x = values.astype(float) if inferred == "numeric" else _parse_numeric_text(values)
        info["numeric"], info["outliers"] = _numeric_profile(x)
        info["rule_violations"] = _rule_violations(str(s.name), x)
    if inferred == "text" and not values.empty:
        info.update(_text_profile(values))
    return info


def build_quality_report(df: pd.DataFrame, missing_limit: float = MISSING_LIMIT) -> dict:
    """Profile a DataFrame. Returns a JSON-friendly dict with a flat list of issues."""
    exact = int(df.duplicated().sum())
    normalized = df.apply(lambda s: _per_distinct(s, lambda v: str(v).strip().lower())
                          if s.dtype == object else s)
    id_col = next((col for col in df.columns if ID_NAME.search(str(col))
                   and df[col].notna().any()
                   and df[col].nunique() / df[col].notna().sum() >= 0.9), None)

    report = {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "missing_limit_pct": round(missing_limit * 100, 1),
        "duplicates": {
            "exact": exact,
            "near": int(normalized.duplicated().sum()) - exact,
            "id_column": id_col,
            "duplicate_ids": int(df[id_col].dropna().duplicated().sum()) if id_col else 0,
        },
        "columns": {str(col): profile_column(df[col]) for col in df.columns},
    }
    report["issues"] = _issues(report)
    return report


def _issues(report: dict) -> list[dict]:
    """Flat list of problems, most serious first. Each: severity, column, kind, message.
    This is the one place findings are worded; the UI and the prompt both use it."""
    issues = []

    def add(severity, column, kind, message):
        issues.append({"severity": severity, "column": column, "kind": kind, "message": message})

    d, limit = report["duplicates"], report["missing_limit_pct"]
    if d["exact"]:
        add("high", None, "duplicate_rows", _n(d["exact"], "exact duplicate row"))
    if d["near"]:
        add("medium", None, "near_duplicate_rows",
            f"{_n(d['near'], 'row')} duplicating others once case and spacing are ignored")
    if d["duplicate_ids"]:
        add("high", d["id_column"], "duplicate_ids", f"{_n(d['duplicate_ids'], 'repeated value')} in ID column")

    for col, c in report["columns"].items():
        if c["missing_pct"] > limit:
            add("high", col, "sparse_column", f"{c['missing_pct']}% missing (over the {limit:g}% limit)")
        elif c["missing_count"]:
            add("low", col, "missing_values", f"{c['missing_count']} missing ({c['missing_pct']}%)")
        if c["placeholder_count"]:
            add("medium", col, "placeholder_missing",
                f"{_n(c['placeholder_count'], 'placeholder value')} (like 'unknown' or '-') that mean missing")
        if c["inferred_type"] in TEXT_TYPE_LABELS:
            formats = c["format_variants"]["count"]
            # one consistent format is easy to convert; several formats are the real problem
            add("medium" if formats > 1 or c["inferred_type"] == "boolean_text" else "low", col,
                "stored_as_text", f"{TEXT_TYPE_LABELS[c['inferred_type']]} stored as text"
                + (f" in {formats} formats: {c['format_variants']['examples']}" if formats > 1 else ""))
        if c["rule_violations"]["count"]:
            rule = c["rule_violations"]
            add("high", col, "impossible_values",
                f"{_n(rule['count'], 'value')} breaking '{rule['rule']}': {rule['examples']}")
        if c["outliers"]["count"]:
            add("medium", col, "outliers",
                f"{_n(c['outliers']['count'], 'outlier')} (IQR): {c['outliers']['examples']}")
        if c["text"]["variant_group_count"]:
            groups = [list(g) for g in c["text"]["variant_groups"][:3]]
            add("medium", col, "spelling_variants",
                f"{_n(c['text']['variant_group_count'], 'value')} written several ways: {groups}")
        if c["text"]["whitespace"]:
            add("low", col, "whitespace", f"{_n(c['text']['whitespace'], 'value')} with stray spaces")
        if c["rare_values"]:
            add("low", col, "rare_values", f"values seen once (possible variants): {c['rare_values']}")

    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(issues, key=lambda i: order[i["severity"]])


# ---------------------------------------------------------------- prompt text

def _column_facts(c: dict) -> list[str]:
    """Neutral facts about a column; problems come from the issue messages instead."""
    facts = [f"stored {c['dtype']}"]
    if c["inferred_type"] in TEXT_TYPE_LABELS or c["inferred_type"] == "empty":
        facts.append(f"holds {c['inferred_type'].replace('_text', ' (as text)')}")
    if c["format_variants"]["count"] == 1:
        facts.append(f"e.g. {c['format_variants']['examples'][0]!r}")
    if c["distinct_values"]:
        facts.append(f"values {c['distinct_values']}")
    if c["date_range"]:
        facts.append(f"range {c['date_range'][0]} to {c['date_range'][1]}")
    if c["numeric"]:
        facts.append(f"min {c['numeric']['min']}, median {c['numeric']['median']}, max {c['numeric']['max']}")
    if c["inferred_type"] == "text":
        facts.append(f"{c['unique']} distinct" + (f", top {list(c['top_values'])}" if c["top_values"] else ""))
    return facts


def format_report_for_prompt(report: dict) -> str:
    """Compact text version of the report for the LLM: facts per column plus that
    column's findings. Severity is left out on purpose: it is our guess, meant for the UI,
    and labels like "serious" would push the model to act on flags instead of judging them."""
    by_column = {}
    for issue in report["issues"]:
        by_column.setdefault(issue["column"], []).append(issue["message"])

    rows, cols = report["shape"]
    lines = [f"Shape: {rows} rows x {cols} columns"]
    lines += [f"Rows: {message}" for message in by_column.get(None, [])]
    lines += ["", "Columns:"]
    for col, c in report["columns"].items():
        lines.append(f"- {col}: " + " | ".join(_column_facts(c) + by_column.get(col, [])))
    return "\n".join(lines)


# ---------------------------------------------------------------- before vs after

def _range(c: dict):
    """min to max of a numeric column, so capping shows even when the outlier count does not."""
    if not c["numeric"]:
        return None
    fmt = lambda v: f"{v:,.2f}".rstrip("0").rstrip(".")
    return f"{fmt(c['numeric']['min'])} to {fmt(c['numeric']['max'])}"


# (kind, label, how to read it from a report or a column profile)
DATASET_METRICS = [
    ("rows", "rows", lambda r: r["shape"][0]),
    ("exact", "exact duplicates", lambda r: r["duplicates"]["exact"]),
    ("near", "near duplicates", lambda r: r["duplicates"]["near"]),
    ("duplicate_ids", "repeated IDs", lambda r: r["duplicates"]["duplicate_ids"]),
]
COLUMN_METRICS = [
    ("type", "type", lambda c: f"{c['dtype']} ({c['inferred_type']})"),
    ("missing", "missing", lambda c: c["missing_count"]),
    ("distinct", "distinct values", lambda c: c["unique"] if c["categorical"] else None),
    ("range", "range", _range),
    ("outliers", "outliers", lambda c: c["outliers"]["count"]),
    ("impossible_values", "impossible values", lambda c: c["rule_violations"]["count"]),
    ("spelling_variants", "values written several ways", lambda c: c["text"]["variant_group_count"]),
    ("whitespace", "stray spaces", lambda c: c["text"]["whitespace"]),
]


def _changed(metrics, before, after, column=None) -> list[dict]:
    changes = []
    for kind, label, read in metrics:
        a, b = read(before), read(after)
        if a != b and a is not None and b is not None:
            changes.append({"column": column, "kind": kind, "message": f"{label} {a} -> {b}"})
    return changes


def compare_reports(before: dict, after: dict) -> list[dict]:
    """What changed between two reports. Each change: column, kind, message."""
    cols0, cols1 = before["columns"], after["columns"]
    changes = _changed(DATASET_METRICS, before, after)
    changes += [{"column": col, "kind": "dropped",
                 "message": f"dropped column (was {cols0[col]['missing_pct']}% missing)"}
                for col in cols0 if col not in cols1]
    changes += [{"column": col, "kind": "added", "message": f"added column ({cols1[col]['dtype']})"}
                for col in cols1 if col not in cols0]
    for col in (c for c in cols0 if c in cols1):
        changes += _changed(COLUMN_METRICS, cols0[col], cols1[col], column=col)
    return changes
