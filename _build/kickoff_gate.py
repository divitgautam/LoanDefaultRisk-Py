"""Kickoff gate (docs/PLAN.md §1): the §5 logistic pipeline, C = 1, on a grouped 20% hold-out of the development rows
must reach ROC-AUC > 0.70. The test rows are never read. Run: .venv/Scripts/python -I _build/kickoff_gate.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from features import FEATURES, logistic_pipeline  # noqa: E402
from results import record  # noqa: E402

d = pd.read_csv(ROOT / "data" / "clean" / "credit.csv")
dev = d[d["split"] == "dev"].reset_index(drop=True)
del d                                                   # the test rows go no further
tr, ho = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(dev, dev["default"], dev["dup_group"]))
m = logistic_pipeline(C=1.0).fit(dev.loc[tr, FEATURES], dev.loc[tr, "default"])
auc = roc_auc_score(dev.loc[ho, "default"], m.predict_proba(dev.loc[ho, FEATURES])[:, 1])
passed = bool(auc > 0.70)
record("kickoff", {"roc_auc": round(float(auc), 4), "threshold": 0.70, "passed": passed,
                   "train_rows": int(len(tr)), "holdout_rows": int(len(ho)), "model": "logistic C=1, PLAN §5 pipeline"})
print(f"kickoff gate: ROC-AUC {auc:.4f} on {len(ho):,} development hold-out rows (train {len(tr):,}) -> {'PASS' if passed else 'MISS'}")
if not passed:
    sys.exit("Gate missed: investigate codes, leakage and split before anything else (PLAN §1).")
