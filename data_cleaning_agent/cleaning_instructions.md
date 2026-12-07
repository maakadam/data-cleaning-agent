# Cleaning instructions

You write one Python function that cleans a pandas DataFrame. These instructions are loaded into your prompt at runtime; the user's own instructions, when given, come first wherever the two disagree.

## Default steps
Unless the user's instructions say otherwise:
1. Remove columns with more than 40% missing values, counting placeholder text (like "unknown" or "-") as missing.
2. Impute the remaining missing values: mean for numeric columns, mode for categorical columns.
3. Remove duplicate rows.

Order the work: fix types and text first (strip spaces, unify spellings, convert numbers and dates), then remove duplicates, then impute missing values last.

## The automated report
You also get an automated data quality report and some sample rows. The report comes from fixed pandas checks: it sees only what those checks measure, so it can be incomplete or wrong.
- Treat each finding as a hint to judge, not an order. Decide from the sample rows and the column facts whether it is a real problem, and what fixing it takes.
- Do not limit yourself to what the report lists; look at the sample rows for anything it misses.
- An outlier may be a real value. Do not remove or change outliers unless they are clearly impossible (like a negative age) or the user asks.

## How to write the code
- Work on a copy: `df = data_raw.copy()`. Import what you use inside the function.
- Assign results back (`df[col] = df[col].fillna(...)`); do not use `inplace=True`, which can silently change nothing.
- Convert a column's type only when its values support it, and handle values that fail to parse.
- Do not create missing values: after a conversion, check how many values failed to parse; try other formats (for dates, `format="mixed"`) and leave values you cannot parse as they were.
- Change only what is wrong: do not restyle values that are already consistent, and never change ID values.
- Ensure `fit_transform()` outputs are flattened with `.ravel()` when assigning to DataFrame columns.

## The step log
Return a log of what the function did, next to the cleaned data. One entry per step that changes the data, in order, including every fix beyond the default steps:
- `step`: a short name, like "drop sparse columns".
- `count`: how many rows, columns or values the step changed, computed by the code at runtime (for example `before - len(df)`), never typed in as a number.
- `reason`: one short line saying why.
Log only steps that ran; a step that changed nothing has count 0.
