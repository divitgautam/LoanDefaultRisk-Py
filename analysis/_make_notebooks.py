"""Builds and executes the analysis notebooks (template v1.3.0) from the cell scripts in analysis/_cells/.

    python analysis/_make_notebooks.py            # build + execute every notebook (outputs saved, charts written to <docs>/eda and <docs>/ds)
    python analysis/_make_notebooks.py --no-exec  # only (re)write the .ipynb files
    python analysis/_make_notebooks.py 02 05      # only notebooks whose number is listed

A cell script is plain Python: a line `# %%` starts a code cell, `# %% [markdown]` starts a markdown cell whose lines are written as `# text`.
Settings: config.json (or ANALYSIS_CONFIG=path); "kernel" names the Jupyter kernel (register the project venv with
`.venv/Scripts/python -m ipykernel install --user --name <kernel>`; default "python3" runs whatever Jupyter resolves, often Anaconda). Needs: nbformat, nbclient, ipykernel, seaborn, pandas, scipy, statsmodels, scikit-learn, matplotlib.
"""
import re
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
import json, os  # noqa: E402
KERNEL = json.loads(Path(os.environ.get("ANALYSIS_CONFIG") or HERE / "config.json").read_text(encoding="utf-8")).get("kernel") or "python3"
CELLS = HERE / "_cells"
BOOKS = {
    "00_load_clean": ["00_load_clean.py"],
    "01_audit": ["01_audit.py"],
    "02_eda": ["02_eda.py"],
    "03_models": ["03_models.py"],
    "04_explain": ["04_explain.py"],
    "05_fairness": ["05_fairness.py"],
    "06_review": ["06_review.py"],
}


def parse(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if not body.strip():
            return
        if kind == "md":
            body = "\n".join(re.sub(r"^# ?", "", ln) for ln in body.split("\n"))
            cells.append(nbf.v4.new_markdown_cell(body))
        else:
            cells.append(nbf.v4.new_code_cell(body))

    for ln in text.split("\n"):
        if ln.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in ln else "code"), []
        else:
            buf.append(ln)
    flush()
    return cells


def build(name, files):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": KERNEL, "display_name": KERNEL, "language": "python"}
    for f in files:
        book.cells += parse((CELLS / f).read_text(encoding="utf-8"))
    return book


def main(argv):
    execute = "--no-exec" not in argv
    pick = [a for a in argv if not a.startswith("--")]
    for name, files in BOOKS.items():
        if pick and name[:2] not in pick:
            continue
        book = build(name, files)
        path = HERE / f"{name}.ipynb"
        if execute:
            print(f"executing {name} ({len(book.cells)} cells) on kernel {KERNEL} ...", flush=True)
            NotebookClient(book, timeout=1200, kernel_name=KERNEL, resources={"metadata": {"path": str(HERE)}}).execute()
        nbf.write(book, path)
        print("wrote", path.name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
