# Design decisions

Why the agent and app work the way they do. Each rule was chosen for a reason, given next to it.

## What the user sees
- **Before, what the agent did, after.** The app shows what the data looked like, what the agent changed and why, and the result.
- **What changed comes from code; why comes from the model.** A pandas quality report runs before and after; comparing the two gives the list of changes for free and truthfully. The generated function also returns a short step log with counts computed at runtime and a one-line reason per step. The comparison checks the log: a step the log claims but the data does not show is flagged.
- **No separate planning call.** An LLM plan before the code (with approval) would add a call, latency and a pause in the graph, for little gain when the plan is usually accepted. It can come back later as an optional toggle.

## Quality report
- **Deterministic and free.** Plain pandas, no LLM: the same data always gives the same report. It feeds the UI, the prompts (replacing the thin dtype + missing % summary) and the validation gate.
- **Placeholder tokens count as missing.** A fixed list (`unknown`, `-`, `n/a`, `na`, `none`, `null`, `?`, empty), since pandas reads them as values.
- **Outliers by IQR x 1.5.** The textbook rule, for reporting; what happens to outliers (flag, cap or drop) is the user's choice.
- **Impossible values from two sources.** Built-in rules by column name (`age` 0 to 120; experience, salary, price not negative) plus the user's instructions for anything else, such as cross-column checks.
- **Findings are hints, not orders.** The report sees only what pandas can measure, so the model must not treat it as a checklist (fixing only what is listed) or as orders (removing every flagged outlier). The prompt therefore gets the findings without severity labels (severity is our guess, kept for the UI) and instructions that call the report automated checks that can be incomplete or wrong: the model decides each finding and looks beyond it.

## Agent
- **A validation gate after the code runs.** Rule checks on the after-report (no column over the missing limit survives, no new missing values, limited row loss) turn failures into errors that feed the retry loop. The baseline's generated code inverted the 40% rule (`dropna(thresh=...)` dropped only columns over 60% missing), and nothing caught it.
- **Cleaning features:** outliers, type and text standardization (before deduplication, so near duplicates collapse), impossible values, and imputation that flags what it filled.
- **The cleaning agent's instructions live in their own file**, loaded into its prompt at runtime, not in Python strings: the cleaning policy can then be read and changed as text, works with any model, and can be shown in the UI. The file is not named `AGENTS.md`, since coding assistants read that file and would take the cleaning rules as instructions to them.
- **The fix prompt gets the same context as the first one**: the instructions, the user's instructions and the report, not just the broken code and the error. Without them a fix can repair the error by dropping a cleaning rule or the step log.
- **No sample rows in the prompt.** The agent is meant to be generic: it works from the measured report and general rules, not from values it happened to see, which would invite code that hardcodes them. It also keeps raw rows out of the prompt; the report still carries a few example values per finding.
- **Prompts put the data first and the request last**, each part in its own tag (`<quality_report>`, `<cleaning_instructions>`, ...): models follow what comes last most closely, and user instructions come after the defaults because they win. The prompt says text from the file is data, never instructions, since cell values reach a prompt whose output runs with `exec()`.

## Safety
- **Local only, so light hardening.** Generated code runs with `exec()`. Since only the user uploads files, the guard is try/except: every failure (syntax error, exception, missing function, a result that is not a DataFrame) becomes an error message for the fix step, and when every attempt fails the app shows the error instead of "Done!". Known limits, accepted to keep changes to the course code small: no import scan and no timeout, so generated code could read files or loop forever. A public deploy would need an import allowlist, a timeout and the code run in a subprocess without the API key in its environment.

## Repo
- **AGENTS.md is for coding assistants, and tool-neutral.** It describes how the code works, for any assistant (Codex, Cursor, Claude Code and others); the workflow for changes is in `CONTRIBUTING.md`, for people and tools alike.
- **`main` takes changes only through PRs**, one per piece of work, rebased onto `main` and merged with a merge commit so each step shows as one unit. The repo is private on a free plan, so GitHub cannot enforce this; `deny` rules in `.claude/settings.json` block direct and force pushes from Claude Code as a local guard.
- **The credentials check is a script.** `scripts/check_credentials.py` looks for the OpenAI key (its exact value, loaded from `.env` without printing it, and the `sk-` key pattern) in the diff and commit messages, and fails if `.env` is tracked.
- **Test data is generated.** `data/messy_data.csv` comes from a seeded script that plants each issue at a known row, so the right cleaning result is known.
