# Local Defense Experiment Setup

This directory contains the local-first, numbered-cell implementation (`cells/01_*.py`–`cells/07_*.py`)
and a generated notebook (`notebooks/opinion_defense_experiment.ipynb`) derived from
`Copy_of_AmaSum_Attack_Pilot_100_Reviews___final (4).ipynb`.

The execution path is pure local Python and does **not** depend on Google Colab, Google Drive mounting,
or automatic `%pip install` inside notebook cells.

## 1. Environment Setup (`.venv`)

Create an isolated virtual environment inside `defense_experiment/.venv` and install dependencies explicitly:

```powershell
# From D:\PhD\gravity\projects\700 course
python -m venv defense_experiment\.venv
defense_experiment\.venv\Scripts\python.exe -m pip install --upgrade pip
defense_experiment\.venv\Scripts\python.exe -m pip install -r defense_experiment\requirements-dev.txt
defense_experiment\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
```

For runtime-only dependencies (without test/notebook runners), install `requirements.txt` instead of `requirements-dev.txt`.

## 2. Running Locally (Offline by Default)

Live API execution is **disabled by default** (`RUN_API = False`). Running cells `01`–`07` reads no
credentials and makes no network or API calls:

```powershell
# Run numbered cells 01-07 locally in one shared namespace
defense_experiment\.venv\Scripts\python.exe defense_experiment\tools\run_cells.py --upto 7

# Rebuild and verify the generated notebook matches cells/*.py
defense_experiment\.venv\Scripts\python.exe defense_experiment\tools\build_notebook.py
defense_experiment\.venv\Scripts\python.exe defense_experiment\tools\build_notebook.py --check

# Run offline validation tests inside .venv
defense_experiment\.venv\Scripts\python.exe -m pytest defense_experiment\tests -v
```

## 3. Credentials & Cost Controls (For Future Approved Live Runs Only)

- Store API credentials only in your local environment (e.g., `GEMINI_API_KEY`), never in source files,
  configuration JSON, notebook outputs, or logs.
- `LiveGeminiClient` only reads the configured environment variable lazily when `run_api=True` (strict
  Python boolean) and a live call is dispatched.
- **Budget caveat:** `max_usd_budget` is an approximate local stopping threshold computed from configured
  token rates and pre-dispatch token estimates. It helps prevent runaway spending, but it **cannot guarantee
  or replace** the API provider's actual invoice or account billing limits. Always pair it with `max_calls`
  (hard physical attempt cap including retries) and provider-side billing limits.
- Dataset-preparation metadata (such as `final/config.json`, which records `claude-sonnet-5-5` used for
  tagging) is strictly separate from experiment client configuration and is rejected by
  `ModelClientConfig.from_experiment_config()`.
