"""Hand-built checks for metrics.py. Run: .venv/Scripts/python -I analysis/test_metrics.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import calib_gap, calib_table, cost  # noqa: E402

# 10 clients, 3 defaults. Flag 4: catches 2 defaults (TP), misses 1 (FN), 2 false flags (FP).
y    = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
flag = [1, 1, 0, 1, 1, 0, 0, 0, 0, 0]
assert cost(y, flag) == (5 * 1 + 2) / 10 == 0.7
assert cost(y, flag, ratio=2) == (2 * 1 + 2) / 10
assert cost(y, [1] * 10) == 7 / 10                      # flag-all = share of non-defaults
assert cost(y, [0] * 10) == 5 * 3 / 10                  # flag-none = ratio * default rate

# 4 rows, 2 bins of 2. Bin 0: p 0.1, 0.3 (mean 0.2), y 0, 0 (rate 0) -> gap 0.2. Bin 1: p 0.6, 0.8 (mean 0.7), y 1, 0 -> gap 0.2.
p, y2 = [0.8, 0.1, 0.6, 0.3], [0, 0, 1, 0]
t = calib_table(y2, p, bins=2)
assert list(t["n"]) == [2, 2] and abs(t["gap"].iloc[0] - 0.2) < 1e-12 and abs(t["gap"].iloc[1] - 0.2) < 1e-12
assert abs(calib_gap(y2, p, bins=2) - 0.2) < 1e-12
# Unequal bins (5 rows, 2 bins -> sizes 3 and 2): bin 0 p .1,.2,.3 y 0,0,1 (gap |.2-.333|); bin 1 p .8,.9 y 1,1 (gap .15).
g = calib_gap([0, 0, 1, 1, 1], [.1, .2, .3, .8, .9], bins=2)
assert abs(g - (3 * abs(0.2 - 1 / 3) + 2 * 0.15) / 5) < 1e-12
# Ties share a bin: a perfectly calibrated constant score has gap 0, whatever the row order.
assert calib_gap([1, 0, 0, 0] * 25, [0.25] * 100) < 1e-12
assert calib_gap([0, 0, 0, 1] * 25, [0.25] * 100) < 1e-12
print("metrics tests pass")
