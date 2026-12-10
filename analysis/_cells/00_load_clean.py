# %% [markdown]
# # 00 · Load and clean
# Loads `data/clean/credit.csv` (written only by `_build/prepare.py`) and asserts it against `reference.json` (R1).
# Every later notebook loads the same table through `data_io.credit()`, so a number can only differ if the data differ.
# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from _setup import *
from data_io import *
print(cfg["project"], "| python:", sys.executable, "| data folder exists:", DATA.exists())
# %% [markdown]
# ## Clean table against R1 (`data/clean/reference.json`, written by `_build/reconcile.py`)
# %%
ref = reference()
d = credit()
assert ref["r1_passed"], "R1 failed: see docs/reconciliation.md"
assert len(d) == ref["rows"] and int(d["default"].sum()) == ref["defaults"]
assert "ID" not in d.columns                                    # pii column never loaded
assert set(d["split"]) == {"dev", "test"} and d.groupby("dup_group")["split"].nunique().max() == 1
assert (d["split"] == "test").sum() == 6_000
print(f"credit.csv matches R1: {len(d):,} rows, {d['default'].sum():,} defaults ({d['default'].mean():.2%}); "
      f"dev {(d.split == 'dev').sum():,} / test {(d.split == 'test').sum():,}; no duplicate group spans the split")
