"""Shared helpers for the numbered cell files (used by run_cells.py and build_notebook.py)."""
import re
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
CELLS_DIR = EXPERIMENT_DIR / "cells"
NOTEBOOK_PATH = EXPERIMENT_DIR / "notebooks" / "opinion_defense_experiment.ipynb"

_CELL_NAME = re.compile(r"^(\d{2})_[a-z0-9_]+\.py$")


def discover_cells(cells_dir=CELLS_DIR):
    """Return the numbered cell files in execution order."""
    files = [p for p in Path(cells_dir).iterdir() if _CELL_NAME.match(p.name)]
    files.sort(key=lambda p: p.name)
    numbers = [int(p.name[:2]) for p in files]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"Duplicate cell numbers in {cells_dir}: {numbers}")
    return files


def cell_number(path):
    return int(Path(path).name[:2])


def read_cell(path):
    """Cell text exactly as stored; this is both what runs locally and what goes into the notebook."""
    return Path(path).read_text(encoding="utf-8")
