"""Calibration, threshold, cluster bootstrap and the disparity rule (docs/PLAN.md §5, §7).

Bootstrap: resample dup_group clusters with replacement; a resample is a vector of row weights (rows of a drawn cluster
get its draw count), so every metric below takes optional weights w. Thresholds stay fixed inside the bootstrap.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

GRID = np.round(np.arange(0.005, 0.996, 0.005), 3)
SPARSE_ROWS, SPARSE_DEFAULTS = 100, 20


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_sigmoid(raw, y):
    """Platt scaling on the logit of the raw score; returns a function raw -> calibrated probability."""
    m = LogisticRegression(alpha=1e-6, max_iter=1000).fit(_logit(raw).reshape(-1, 1), np.asarray(y))
    return lambda r: m.predict_proba(_logit(r).reshape(-1, 1))[:, 1]


def crossfit_sigmoid(raw, y, fold):
    """OOF-calibrated scores: the calibrator for fold k is fitted on the other folds' OOF scores."""
    raw, y, fold = np.asarray(raw), np.asarray(y), np.asarray(fold)
    out = np.empty(len(raw))
    for k in np.unique(fold):
        out[fold == k] = fit_sigmoid(raw[fold != k], y[fold != k])(raw[fold == k])
    return out


def cost_w(y, flag, ratio=5, w=None):
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    return float((w * (ratio * (y & ~flag) + (~y & flag))).sum() / w.sum())


def best_threshold(y, p, ratio=5):
    """Grid 0.005..0.995; flag when p >= t; minimise cost; ties go to the higher t (fewer flags)."""
    y, p = np.asarray(y, bool), np.asarray(p)
    costs = np.array([cost_w(y, p >= t, ratio) for t in GRID])
    i = np.flatnonzero(costs == costs.min())[-1]
    return float(GRID[i]), float(costs[i])


def cluster_weights(groups, n_boot=2000, seed=42):
    """Yields row-weight vectors, one per bootstrap resample of clusters."""
    codes, uniq = pd.factorize(np.asarray(groups))
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draws = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield draws[codes]


def rates(y, flag, w=None):
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pos, neg = (w * y).sum(), (w * ~y).sum()
    return {"n": w.sum(), "defaults": pos, "selection": (w * flag).sum() / w.sum(),
            "tpr": (w * (y & flag)).sum() / pos if pos else np.nan, "fpr": (w * (~y & flag)).sum() / neg if neg else np.nan}


def group_table(y, flag, groups):
    """Point estimates per group, with the sparse mark (fewer than 100 rows or 20 defaults)."""
    y, flag, groups = np.asarray(y), np.asarray(flag), np.asarray(groups)
    t = pd.DataFrame({g: rates(y[groups == g], flag[groups == g]) for g in pd.unique(groups)}).T
    t["sparse"] = (t["n"] < SPARSE_ROWS) | (t["defaults"] < SPARSE_DEFAULTS)
    return t


def disparity(y, flag, groups, clusters, n_boot=2000, limit=0.10):
    """For TPR and FPR: among non-sparse groups, the highest and lowest group on the point estimate; the gap between that
    pair with a 95% cluster-bootstrap CI. Fails when gap > limit and the CI excludes 0."""
    y, flag, groups = np.asarray(y, bool), np.asarray(flag, bool), np.asarray(groups)
    t = group_table(y, flag, groups)
    ok = t[~t["sparse"].astype(bool)]
    out = {}
    for m in ["tpr", "fpr"]:
        hi, lo = ok[m].astype(float).idxmax(), ok[m].astype(float).idxmin()
        gap = float(ok.loc[hi, m] - ok.loc[lo, m])
        bh, bl = groups == hi, groups == lo
        boots = [rates(y[bh], flag[bh], w[bh])[m] - rates(y[bl], flag[bl], w[bl])[m]
                 for w in cluster_weights(clusters, n_boot)]
        lo_ci, hi_ci = np.nanpercentile(boots, [2.5, 97.5])
        out[m] = {"high": str(hi), "low": str(lo), "gap": gap, "ci": [float(lo_ci), float(hi_ci)],
                  "fails": bool(gap > limit and lo_ci > 0)}
    return t, out
