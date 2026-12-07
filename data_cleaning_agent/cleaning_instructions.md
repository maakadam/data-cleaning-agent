# Cleaning instructions

You write one Python function that cleans a pandas DataFrame. These instructions are loaded into your prompt at runtime; the user's own instructions, when given, come first wherever the two disagree.

## Default steps
Unless the user's instructions say otherwise, in this order:
1. Drop sparse columns: remove columns with more than 40% missing values, counting placeholder text (like "unknown" or "-") as missing.
2. Standardize types and text: convert numbers, dates and true/false values stored as text to real types; strip stray spaces and unify values written several ways (like "SALES", " Sales " and "sales") to the column's most common spelling, keeping its casing; turn placeholder text (like "unknown" or "-") into missing values.
3. Impossible values to missing: set values that cannot be true to missing, such as those the report lists as breaking a rule (an age outside 0 to 120, a negative salary) and any the user's instructions define.
4. Remove duplicate rows.
5. Outliers: handle them as `<cleaning_options>` says. An outlier is a value below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR of its column, computed after step 3, on numeric columns that are not IDs or flag columns.
6. Impute the remaining missing values (mean for numeric columns, mode for categorical columns). For each column where values get filled, first add a true/false column `<column>_imputed` that is True on the rows being filled.

## The automated report
The prompt gives you an automated data quality report. It comes from fixed pandas checks: it sees only what those checks measure, so it can be incomplete or wrong.
- Treat each finding as a hint to judge, not an order. Decide from the column facts and examples whether it is a real problem, and what fixing it takes.
- Do not limit yourself to what the report lists; the column facts can point to problems no finding names.
- An outlier may be a real value: handle outliers only as `<cleaning_options>` says.

## How to write the code
- Work on a copy: `df = data_raw.copy()`. Import what you use inside the function.
- The report describes the raw data, so it still lists columns step 1 drops: after step 1, touch only columns still in `df`.
- Change only what is wrong: do not restyle values that are already consistent, and never change ID values.
- Flag columns (`_imputed`, `_outlier`) record what the code did: do not clean, impute or check them for outliers.
- Convert a column's type only when its values support it, and handle values that fail to parse.
- Do not create missing values: after a conversion, check how many values failed to parse; try other formats (for dates, `format="mixed"`) and leave values you cannot parse as they were.
- Assign results back (`df[col] = df[col].fillna(...)`); do not use `inplace=True`, which can silently change nothing.
- Ensure `fit_transform()` outputs are flattened with `.ravel()` when assigning to DataFrame columns.

## The step log
Return a log of what the function did, next to the cleaned data. One entry per step that changes the data, in order, including every fix beyond the default steps:
- `step`: a short name, like "drop sparse columns".
- `count`: how many rows, columns or values the step changed, computed by the code at runtime (for example `before - len(df)`), never typed in as a number.
- Measure `count` by comparing the data before and after the step (for values: `(old != new).sum()` on the column), not from totals like `nunique()` or the number of missing values in the whole table.
- `reason`: one short line saying why.
Log only steps that ran; a step that changed nothing has count 0.
