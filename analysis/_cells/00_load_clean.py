# %% [markdown]
# # 00 · Load and clean
# Loads `data/clean/credit.csv` (written only by `_build/prepare.py`) and asserts it against `reference.json` (R1).
# Phase 0 stub: checks the kit loads; the asserts are added in Phases 1–4 (docs/PLAN.md).
# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from _setup import *
from data_io import *
print(cfg["project"], "| python:", sys.executable, "| data folder exists:", DATA.exists())
