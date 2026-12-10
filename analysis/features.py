"""Model features and the logistic pipeline, shared by the kickoff gate (Phase 1) and the models (Phase 5). docs/PLAN.md §5.

Protected attributes (SEX, AGE, MARRIAGE), anything derived from them, and ID are never features.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MONTHS = ["SEP", "AUG", "JUL", "JUN", "MAY", "APR"]
PAY = [f"PAY_{m}" for m in MONTHS]
BILL = [f"BILL_{m}" for m in MONTHS]
PAYAMT = [f"PAYAMT_{m}" for m in MONTHS]
UTIL = [f"UTIL_{m}" for m in MONTHS]
AMOUNTS = ["LIMIT_BAL", *BILL, *PAYAMT]
FEATURES = ["LIMIT_BAL", "EDUCATION", *PAY, *BILL, *PAYAMT, *UTIL]
PROTECTED = ["SEX", "AGE", "MARRIAGE"]
assert not set(FEATURES) & set(PROTECTED + ["ID"])


def add_utilisation(d):
    """UTIL_m = BILL_m / LIMIT_BAL (LIMIT_BAL > 0 is asserted in prepare.py)."""
    for m in MONTHS:
        d[f"UTIL_{m}"] = d[f"BILL_{m}"] / d["LIMIT_BAL"]
    return d


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _pool_pay(x):
    return np.minimum(x, 3)          # PAY status values >= 3 pooled into one category


def logistic_pipeline(C=1.0):
    """One-hot PAY (>= 3 pooled) and EDUCATION; sign(x)*log1p(|x|) then standardise amounts; standardise utilisation; L2."""
    pre = ColumnTransformer([
        ("pay", Pipeline([("pool", FunctionTransformer(_pool_pay)),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), PAY),
        ("edu", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"]),
        ("amt", Pipeline([("slog", FunctionTransformer(_slog)),
                          ("sc", StandardScaler())]), AMOUNTS),
        ("util", StandardScaler(), UTIL),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(alpha=1 / C, max_iter=2000))])  # sklearn 1.10: alpha = 1/C replaces C
