"""01 · Local setup
Origin: original notebook cell 0 (environment setup) plus the imports that cells 2, 3, 4, 6, 12 and 17 each did on their own.

Changes from the original:
- Genuinely local Python execution: removes Google Colab detection and automatic Google Drive mounting (the original cell 0 raised "credential propagation was unsuccessful").
- Dependency installation is managed explicitly via the project `.venv` and `requirements.txt` / `requirements-dev.txt` (see `README.md`), not inside notebook cells.
- Imports are gathered here. `time`, `uuid` and `datetime` were imported late (cell 17) but used earlier (cell 12/13); they are imported up front.
- `display` falls back to `print` outside IPython so the same code runs in plain Python and Jupyter.
This cell reads no credentials and makes no network or API calls.
"""
import io
import json
import os
import random
import secrets
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

try:
    from IPython.display import display
except ImportError:  # plain Python (local run_cells.py)

    def display(obj):
        print(obj)


print(
    f"Setup OK | python {sys.version.split()[0]} ({sys.executable}) | "
    f"pandas {pd.__version__} | mode=local"
)
print("No credentials are read and no API calls are made by cells 01-08.")
