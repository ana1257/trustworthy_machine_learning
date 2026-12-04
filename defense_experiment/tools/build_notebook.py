"""Generate the local Jupyter notebook from the numbered cell files.

    python defense_experiment/tools/build_notebook.py          # (re)write the notebook
    python defense_experiment/tools/build_notebook.py --check  # exit 1 if it is out of date

Each numbered cell file becomes one code cell whose text is the file's text, unchanged, preceded
by a markdown cell made from the file's docstring.  Dependency installation is handled explicitly
via the project `.venv` and `requirements.txt` / `requirements-dev.txt` (see `README.md`), NOT
via an automatic `%pip install` cell inside the notebook.
Never edit the generated notebook by hand: edit `cells/*.py` and rebuild.
"""
import argparse
import ast
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells_common import NOTEBOOK_PATH, discover_cells, read_cell  # noqa: E402

TITLE_MARKDOWN = (
    "# AmaSum prompt-injection defense experiment (local numbered-source build)\n\n"
    "**Generated** from `defense_experiment/cells/*.py` by `tools/build_notebook.py`. "
    "Do not edit this notebook directly; edit the numbered files and rebuild.\n\n"
    "**Environment:** Run this notebook using the project `.venv` kernel (see `defense_experiment/README.md` "
    "for explicit environment setup and `requirements-dev.txt` installation). This notebook intentionally "
    "contains **no** automatic `%pip install` cell and **no** Google Drive mount.\n\n"
    "Cells `01`–`09` (local setup, configuration, data loading and validation, product selection, "
    "local model client/logging, summarizer/judge, Defense 1 + Defense 2, the adaptive 20-attempt "
    "attack loop, and the offline resumable paired-comparison runner) are present. Live API execution "
    "is **off** (`RUN_API = False`) and running all cells reads no credentials and makes no paid API calls."
)


def build_notebook(cells_dir=None):
    files = discover_cells(cells_dir) if cells_dir else discover_cells()
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = [new_markdown_cell(TITLE_MARKDOWN)]
    cells[0]["id"] = "title"
    for path in files:
        doc = ast.get_docstring(ast.parse(read_cell(path))) or path.stem
        head, _, body = doc.partition("\n")
        md = new_markdown_cell(f"## {head}\n\n{body.strip()}" if body.strip() else f"## {head}")
        md["id"] = f"md-{path.stem}"
        code = new_code_cell(read_cell(path))
        code["id"] = f"code-{path.stem}"
        code["metadata"] = {"source_file": f"cells/{path.name}"}
        cells.extend([md, code])
    nb.cells = cells
    nbformat.validate(nb)
    return nb


def notebook_text(cells_dir=None):
    return nbformat.writes(build_notebook(cells_dir), version=4) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the notebook is out of date")
    parser.add_argument("--out", type=Path, default=NOTEBOOK_PATH)
    args = parser.parse_args()
    text = notebook_text()
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.is_file() else None
        if current != text:
            print(f"OUT OF DATE: {args.out}")
            sys.exit(1)
        print(f"up to date: {args.out}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
