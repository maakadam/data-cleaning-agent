# Data Cleaning Agent

A LangGraph agent that asks an LLM to write pandas code for cleaning a CSV, runs that code, and retries with a fix when it fails. A Streamlit app wraps it. It runs locally.

## Layout
```
data_cleaning_agent/
  data_cleaning_agent.py   the graph: generate code -> execute -> fix and retry
  utils.py                 code extraction, execution, fix prompt plumbing
  quality_report.py        deterministic pandas profile of a DataFrame, before and after
  cleaning_instructions.md the cleaning agent's policy, loaded into its prompts at runtime
app.py                     Streamlit UI
data/                      sample_data.csv, messy_data.csv (issues planted at known rows)
scripts/                   make_messy_data.py (regenerates messy_data.csv), show_quality_report.py, check_credentials.py
tests/                     pytest
Makefile                   shortcuts for the commands below
Dockerfile                 image for the app; .dockerignore keeps .env and local files out
```

## Setup and commands
- Python 3.9 to 3.12 (not 3.9.7), dependencies through Poetry: `poetry install`.
- Run Python with `poetry run python ...` from the repo root.
- App: `poetry run streamlit run app.py`. Tests: `poetry run pytest`.
- Docker: `docker build -t data-cleaning-agent .`, then `docker run --rm --env-file .env -p 8501:8501 data-cleaning-agent` and open http://localhost:8501. The key reaches the container only through `--env-file`; `.dockerignore` keeps `.env` out of the image.
- Shortcuts in `Makefile`: `make install`, `make run`, `make test`, `make check` (tests and the credentials check), `make docker` (build and start the container in the background), `make stop`.
- The LLM needs `OPENAI_API_KEY` in `.env`. Never read, print or commit `.env`; code loads it with python-dotenv.

## How the code is meant to work
- The model writes the cleaning code; pandas measures the data. Anything shown to the user as a fact (counts, before/after, what changed) comes from code, never from the model's own claims.
- The quality report is plain pandas and deterministic. It feeds the UI and the prompts, so it stays free of LLM calls.
- The agent is not tied to one model provider; it takes any LangChain chat model.
- Generated code runs with `exec()`. Keep it inside error handling so a failure reaches the retry loop instead of crashing.
- Test against `data/messy_data.csv`: the right cleaning result is known. Change it only by editing and rerunning `scripts/make_messy_data.py`.
- Design decisions and their reasons are in `DECISIONS.md`; read it before changing behavior, and update it when a change sets or drops a rule.
- How changes reach `main` is in `CONTRIBUTING.md`.
