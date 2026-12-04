"""Run the numbered cell files locally, in order, in ONE shared namespace (like notebook cells).

Usage (from anywhere inside the project):
    python defense_experiment/tools/run_cells.py --upto 4

The files are executed as written; nothing is rewritten.  No cell in 01-04 reads credentials
or calls an API.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells_common import CELLS_DIR, cell_number, discover_cells, read_cell  # noqa: E402


def run_cells(upto=None, start=1, cells_dir=CELLS_DIR, namespace=None):
    """Execute cells start..upto (all by default) and return the shared namespace."""
    ns = {"__name__": "__main__"} if namespace is None else namespace
    for path in discover_cells(cells_dir):
        num = cell_number(path)
        if num < start:
            continue
        if upto is not None and num > upto:
            break
        print(f"\n########## {path.name} ##########")
        exec(compile(read_cell(path), str(path), "exec"), ns)
    return ns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upto", type=int, default=None, help="last cell number to run")
    args = parser.parse_args()
    run_cells(args.upto)
