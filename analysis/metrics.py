"""The two metrics no library provides (docs/PLAN.md §3). Everything else: scikit-learn and Fairlearn.

    cost(y, flag, ratio=5)        # (ratio * FN + FP) / N, the brief's review cost per client
    calib_gap(y, p, bins=10)      # count-weighted mean |mean p - default rate| over equal-frequency bins; also the table
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def cost(y, flag, ratio=5):
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    fn = np.sum(y & ~flag)
    fp = np.sum(~y & flag)
    return float((ratio * fn + fp) / len(y))


def calib_table(y, p, bins=10):
    """Equal-frequency bins on rank: n, mean prediction, default rate, gap. Tied scores share a bin (bin of the tie's lowest
    rank), so bins can be unequal when scores tie (isotonic steps) and row order never changes the result."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = (rankdata(p, method="min") - 1) * bins // len(p)
    t = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"), rate=("y", "mean"))
    t["gap"] = (t["mean_p"] - t["rate"]).abs()
    return t


def calib_gap(y, p, bins=10):
    t = calib_table(y, p, bins)
    return float((t["n"] * t["gap"]).sum() / t["n"].sum())
