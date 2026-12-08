# Data Cleaning Agent

An AI-powered data cleaning agent that cleans messy CSV files using LangChain and LangGraph. An LLM writes pandas code for the file, the agent runs it, and if the code fails it sends the error back for a fix. A Streamlit app shows the data quality before and after, measured by pandas rather than taken from the model's word.

## What this version adds

Built on the course's starting agent (drop sparse columns, remove duplicates, fill missing values):

**Three new cleaning features**
- **Standardization**: numbers, dates and yes/no values stored as text become real types; values written several ways (`SALES`, ` Sales `, `sales`) become one; placeholder text (`unknown`, `-`) becomes missing.
- **Impossible values to missing**: values that cannot be true, such as an age of 212 or -2 years of experience, are set to missing and then filled. Every filled value is marked in a new `<column>_imputed` column, so you can tell real values from filled ones.
- **Outlier handling**: values far outside a column's normal range (1.5 x IQR) are flagged in an `<column>_outlier` column, capped at the range limits, or dropped. You choose which in the app; flagging is the default, since an outlier can be a real value.

**A Streamlit UI with data quality insights**
- On upload, before any LLM call: rows, missing cells, duplicates and a list of issues found by pandas checks.
- After cleaning, in tabs: before/after numbers, **What changed** (measured by comparing the data before and after), the agent's own list of steps, the cleaned data with a download button, and the generated code.
- Settings for outlier handling and optional extra instructions.

**Docker**: a `Dockerfile` that builds and runs the app, with the API key passed at run time, never stored in the image. A `Makefile` has shortcuts for both.

## How It Works

```mermaid
flowchart TD
    A([Upload a CSV in the app]) --> B[Quality report on the raw data]
    B --> C[LLM writes a cleaning function]
    P[/Cleaning policy + your settings/] --> C
    C --> D[Run the function on the data]
    D -- error --> E[LLM fixes the code, given the error and the failing line]
    E --> D
    D -- success --> F[Quality report on the cleaned data]
    F --> G([App shows before vs after, what changed, steps, data and code])
    D -- still failing after 3 fixes --> H([App shows the error and the last code])

    classDef llm fill:#ede7f6,stroke:#5e35b1,color:#1a1a1a
    classDef pandas fill:#e3f2fd,stroke:#1e88e5,color:#1a1a1a
    class C,E llm
    class B,D,F pandas
```

Purple steps use the LLM; blue steps are plain Python and pandas.

1. **Measure**: pandas builds a data quality report on the uploaded file (types, missing values, duplicates, suspicious values). No LLM involved.
2. **Generate**: the LLM gets the report, the cleaning policy (`data_cleaning_agent/cleaning_instructions.md`) and your settings, and writes a cleaning function that also returns a log of its steps.
3. **Execute**: the agent runs the function on your data.
4. **Retry**: if the code fails, the error and the failing line go back to the LLM for a fix (up to 3 attempts).
5. **Compare**: pandas measures the cleaned data the same way as in step 1, and the app shows the difference.

## Setup

### Prerequisites

- **Python 3.9 to 3.12** (the locked numpy version has no Python 3.13 support) - **Note**: Python 3.9.7 is not supported due to a Streamlit compatibility issue
- **Poetry** (dependency manager)
- **OpenAI API Key**
- **Docker** (optional, to run the app in a container)

### Installation Steps

1. **Install Poetry** (if not already installed):
   
   **Windows (PowerShell)**:
   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
   ```
   
   **macOS/Linux**:
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```
   
   After installation, restart your terminal. If `poetry` command is not found:
   - **Windows**: Add `%APPDATA%\Python\Scripts` to your system PATH
   - **macOS/Linux**: Add `export PATH="$HOME/.local/bin:$PATH"` to your `~/.bashrc` or `~/.zshrc`

2. **Install dependencies**:
   ```bash
   poetry install
   ```
   
   This will install all dependencies with the exact versions specified in `poetry.lock`, ensuring consistency across all environments.

3. **Set up your OpenAI API key**:
   
   **Windows**:
   ```powershell
   copy .env.example .env
   ```
   
   **macOS/Linux**:
   ```bash
   cp .env.example .env
   ```
   
   Then edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

### Multiple Python Versions?

If you have multiple Python versions installed and want to use a specific one:

```bash
# Tell Poetry which Python to use
poetry env use python3.11  # or python3.9, python3.10, python3.12, etc.

# Then install dependencies
poetry install
```

Poetry will create a virtual environment with your chosen Python version.

## Usage

### Streamlit Web Interface

```bash
poetry run streamlit run app.py     # or: make run
```

Then:
1. Upload a CSV file. To try it, use `data/messy_data.csv`, which has known problems planted in it.
2. Look at the issues found, choose how to handle outliers, and add instructions if you like.
3. Click "Clean Data", review the tabs, and download the cleaned dataset.

### Docker

Requires Docker Desktop (or another Docker engine) running, and your `.env` file set up as above.

```bash
docker build -t data-cleaning-agent .
docker run --rm --env-file .env -p 8501:8501 data-cleaning-agent
```

Then open http://localhost:8501. Or use the shortcuts: `make docker` builds the image and starts the container in the background, `make stop` stops it.

The API key is not in the image: `.dockerignore` lets in only the app's code, and `--env-file` passes the key to the container when it starts.

### Python API

For programmatic use or integration into data pipelines:

```python
import pandas as pd
from langchain_openai import ChatOpenAI
from data_cleaning_agent import LightweightDataCleaningAgent

# Initialize the agent with an LLM (any LangChain chat model works)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = LightweightDataCleaningAgent(model=llm)

# Load your messy data
df = pd.read_csv("your_data.csv")

# Run the cleaning agent; outlier_action is "flag" (default), "cap" or "drop"
agent.invoke_agent(data_raw=df, outlier_action="flag")

# Get the cleaned dataset (None if every attempt failed; see agent.get_error())
cleaned_df = agent.get_data_cleaned()

# The agent's own log of what it did: [{"step", "count", "reason"}, ...]
steps = agent.get_cleaning_steps()

# Save or use the cleaned data
cleaned_df.to_csv("cleaned_data.csv", index=False)
```

**Optional: Provide custom instructions**

```python
# Give specific cleaning instructions to the agent; they win over the defaults
agent.invoke_agent(
    data_raw=df,
    user_instructions="Remove columns with more than 30% missing values and standardize date formats"
)
```

### Quality report without the LLM

```bash
poetry run python scripts/show_quality_report.py data/messy_data.csv
poetry run python scripts/show_quality_report.py data/messy_data.csv --after cleaned_data.csv
```

## Tests

```bash
poetry run pytest     # or: make test
```

The tests make no LLM calls and need no API key: a fake model stands in for the LLM, and the app is tested with Streamlit's test runner.

## Limitations

- **Run it locally only.** The generated code runs with `exec()` in the app's own process, with the API key in its environment. That is fine on your own machine; a public deploy would need the code isolated first.
- **The LLM does not always follow the cleaning policy.** It can, for example, change the casing of names it should leave alone. That is why the app shows the measured changes next to the agent's own account, and why its step log is labeled as its own claim.
- **The quality report is a set of fixed checks.** It can miss problems or flag real values as suspicious.

## Project Structure

```
data-cleaning-agent/
├── data_cleaning_agent/
│   ├── __init__.py
│   ├── data_cleaning_agent.py     # The agent: generate code -> execute -> fix and retry
│   ├── utils.py                   # Code extraction, safe execution, fix prompt
│   ├── quality_report.py          # Data quality report (pandas only, no LLM)
│   └── cleaning_instructions.md   # The cleaning policy, loaded into the prompts
├── app.py                         # Streamlit interface
├── data/                          # sample_data.csv, messy_data.csv
├── scripts/                       # Test data generator, quality report, credentials check
├── tests/                         # pytest, no LLM calls
├── Dockerfile, .dockerignore      # Container image
├── Makefile                       # Shortcuts: run, test, check, docker, stop
├── pyproject.toml                 # Dependencies configuration
├── poetry.lock                    # Locked dependency versions
├── DECISIONS.md                   # Design decisions and their reasons
└── README.md
```

**Important**: The `poetry.lock` file is committed to ensure all users get identical, tested dependency versions.
