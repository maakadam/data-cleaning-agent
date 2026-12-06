# Data Cleaning Agent

A LangGraph agent that writes and runs pandas code to clean a CSV, with a Streamlit UI. Course project: runs locally as a demo, not deployed.

## Where things live
```
data_cleaning_agent/   the agent (graph, prompts) and utils (code execution, retry)
app.py                 Streamlit UI
data/                  sample_data.csv (baseline), messy_data.csv (planted issues)
scripts/               make_messy_data.py, check_credentials.py
logs/                  generated cleaning code from the last run (gitignored)
```

## Conventions
- Run Python with `poetry run python ...` from the repo root; the app with `poetry run streamlit run app.py`.
- Never read or print `.env`; it holds `OPENAI_API_KEY`. Code may load it with python-dotenv.
- The model writes the cleaning code; deterministic pandas measures the data. Facts shown to the user (counts, before/after) come from code, never from the model's own claims.
- Test against `data/messy_data.csv`: its issues are planted at known rows, so the right result is known. Regenerate it with `scripts/make_messy_data.py`, never by hand.
- Work on a branch and bring it into `main` through a PR; never push to `main` directly and never force-push.
- Branch names: `repo/...` for housekeeping, `feature/...` for a build step, `docs/...` for documentation.
- Rebase onto `main` before opening a PR; merge with a merge commit, not squash.
- Before every push, run `poetry run python scripts/check_credentials.py`; push only on exit 0.
- When a change sets or drops a design rule, add or update one line in `DECISIONS.md`.
