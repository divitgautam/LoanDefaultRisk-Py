"""The only writer of data/clean/credit.csv (docs/PLAN.md §1). Run: .venv/Scripts/python -I _build/prepare.py

Reads the UCI XLS (two header rows), renames columns, keeps raw codes, adds utilisation, dup_group and split.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from features import BILL, MONTHS, PAY, PAYAMT, add_utilisation  # noqa: E402

XLS = ROOT / "data" / "raw" / "uci350" / "default of credit card clients.xls"
XLS_SHA = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"   # data/SOURCE.md
OUT = ROOT / "data" / "clean" / "credit.csv"

assert hashlib.sha256(XLS.read_bytes()).hexdigest() == XLS_SHA, "XLS hash differs from data/SOURCE.md"
d = pd.read_excel(XLS, header=1, engine="xlrd")
RENAME = {"PAY_0": "PAY_SEP", **{f"PAY_{i}": f"PAY_{m}" for i, m in zip(range(2, 7), MONTHS[1:])},
          **{f"BILL_AMT{i}": f"BILL_{m}" for i, m in zip(range(1, 7), MONTHS)},
          **{f"PAY_AMT{i}": f"PAYAMT_{m}" for i, m in zip(range(1, 7), MONTHS)},
          "default payment next month": "default"}
assert set(RENAME) <= set(d.columns), set(RENAME) - set(d.columns)
d = d.rename(columns=RENAME)
assert list(d.columns) == ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY, *BILL, *PAYAMT, "default"]
assert len(d) == 30_000 and d["ID"].is_unique and set(d["default"]) == {0, 1} and (d["LIMIT_BAL"] > 0).all()
assert d.notna().all().all()
d = add_utilisation(d)

# dup_group: rows with identical model-feature values share an id (utilisation follows from BILL and LIMIT_BAL).
key = ["LIMIT_BAL", "EDUCATION", *PAY, *BILL, *PAYAMT]
d["dup_group"] = d.groupby(key, sort=False).ngroup()

# split: fold 0 of a grouped, stratified 5-fold split is the sealed test set (about 20%).
_, test_idx = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(d, d["default"], d["dup_group"]))
d["split"] = "dev"
d.loc[d.index[test_idx], "split"] = "test"
assert d.groupby("dup_group")["split"].nunique().max() == 1, "a duplicate group spans both splits"

OUT.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(OUT, index=False)
dups = d["dup_group"].duplicated(keep=False)
print(f"wrote {OUT.relative_to(ROOT)}: {len(d):,} rows, {d['default'].sum():,} defaults ({d['default'].mean():.2%})")
print(f"duplicate profiles: {dups.sum()} rows in {d.loc[dups, 'dup_group'].nunique()} groups")
print(d.groupby("split")["default"].agg(rows="size", defaults="sum", rate="mean").to_string())
