# %% [markdown]
# # 06 · Data science review (Phase 8)
# The brief's five questions, answered on the sealed test set (6,000 rows) with paired cluster-bootstrap intervals and
# p-values (2,000 resamples of duplicate-profile clusters). Holm correction across the ten tests in Q1, Q3 and Q5.
# Bootstrap p = two-sided share of resamples on the far side of 0, floored at 1/2,000. Writes `review.*`; the prose is in
# docs/data_science_review.md and every number there is checked by `_build/check_facts.py`.
# %%
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import joblib
from IPython.display import display
from sklearn.metrics import roc_auc_score
from _setup import *
from data_io import *
from features import FEATURES
from evaluate import cluster_weights, cost_w, crossfit_sigmoid, fit_sigmoid
from results import record
MODELS, ROOT = Path.cwd().parent / "models", Path.cwd().parent
M = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
oof = pd.read_csv(MODELS / "oof.csv")
d = credit()
test = d[d["split"] == "test"].reset_index(drop=True)
yt = test["default"].to_numpy().astype(bool)
cl = test["dup_group"].to_numpy()
pt = {m: fit_sigmoid(oof[m], oof["default"])(joblib.load(MODELS / f"final_{n}.joblib").predict_proba(test[FEATURES])[:, 1])
      for m, n in [("lr", "logistic"), ("xgb", "xgboost")]}
TH = {(m, r): M["models"]["oof"]["thresholds"][f"{m}_{r}"]["threshold"] for m in ("lr", "xgb") for r in (2, 5, 10)}
assert abs(roc_auc_score(yt, pt["lr"]) - M["test"]["metrics"]["lr"]["roc_auc"]) < 1e-4   # same scores as Phase 5
def bp(draws):
    draws = np.asarray(draws)
    return max(2 * min((draws <= 0).mean(), (draws >= 0).mean()), 1 / len(draws))
# %% [markdown]
# ## Bootstrap on the test set (one pass, all quantities)
# %%
SEXL, MARL = {1: "male", 2: "female"}, {1: "married", 2: "single", 3: "others", 0: "unknown"}
grp = {"sex": test["SEX"].map(SEXL).to_numpy(),
       "age_band": pd.cut(test["AGE"], [0, 29, 44, 59, 200], labels=["<30", "30-44", "45-59", "60+"]).astype(str).to_numpy(),
       "marital": test["MARRIAGE"].map(MARL).to_numpy()}
PAIRS = {(a, r): (v["high"], v["low"]) for a, x in M["test"]["disparity"].items() for r, v in x.items()}
flags = {r: pt["lr"] >= TH[("lr", r)] for r in (2, 5, 10)}
def rate(y, f, w, kind):
    if kind == "tpr":
        return (w * (y & f)).sum() / (w * y).sum()
    return (w * (~y & f)).sum() / (w * ~y).sum()
B = {k: [] for k in ["auc_diff", "cost_diff_5"] + [f"missed_{r}" for r in (2, 5, 10)] + [f"flags_{r}" for r in (2, 5, 10)]
     + [f"cost_{r}" for r in (2, 5, 10)] + [f"{a}.{r}" for a, r in PAIRS]}
for w in cluster_weights(cl):
    B["auc_diff"].append(roc_auc_score(yt, pt["xgb"], sample_weight=w) - roc_auc_score(yt, pt["lr"], sample_weight=w))
    B["cost_diff_5"].append(cost_w(yt, pt["xgb"] >= TH[("xgb", 5)], 5, w) - cost_w(yt, flags[5], 5, w))
    for r in (2, 5, 10):
        B[f"missed_{r}"].append(1000 * (w * (yt & ~flags[r])).sum() / w.sum())
        B[f"flags_{r}"].append(1000 * (w * flags[r]).sum() / w.sum())
        B[f"cost_{r}"].append(cost_w(yt, flags[r], r, w))
    for (a, r), (hi, lo) in PAIRS.items():
        h, l = grp[a] == hi, grp[a] == lo
        B[f"{a}.{r}"].append(rate(yt[h], flags[5][h], w[h], r) - rate(yt[l], flags[5][l], w[l], r))
B = {k: np.array(v) for k, v in B.items()}
ci = lambda k: [round(float(x), 4) for x in np.percentile(B[k], [2.5, 97.5])]
# %% [markdown]
# ## Q1. XGBoost vs logistic regression; Q3. cost ratio; Q5. group gaps; Holm across all ten tests
# %%
point = {"auc_diff": M["test"]["metrics"]["xgb"]["roc_auc"] - M["test"]["metrics"]["lr"]["roc_auc"],
         "cost_diff_5": cost_w(yt, pt["xgb"] >= TH[("xgb", 5)], 5) - cost_w(yt, flags[5], 5)}
R3 = pd.DataFrame({r: {"threshold": TH[("lr", r)], "flags_per_1000": 1000 * flags[r].mean(),
                       "missed_per_1000": 1000 * (yt & ~flags[r]).mean(), "cost": cost_w(yt, flags[r], r),
                       "flag_all": cost_w(yt, np.ones_like(yt), r), "flag_none": cost_w(yt, np.zeros_like(yt), r)} for r in (2, 5, 10)}).T
display(R3.round(4))
tests = {"Q1 test AUC, XGBoost − logistic": B["auc_diff"],
         "Q1 test cost at 5:1, XGBoost − logistic": B["cost_diff_5"],
         "Q3 missed per 1,000, 10:1 − 5:1": B["missed_10"] - B["missed_5"],
         "Q3 missed per 1,000, 2:1 − 5:1": B["missed_2"] - B["missed_5"]}
tests.update({f"Q5 {a} {r.upper()}, {PAIRS[(a, r)][0]} − {PAIRS[(a, r)][1]}": B[f"{a}.{r}"] for a, r in PAIRS})
pts = {"Q1 test AUC, XGBoost − logistic": point["auc_diff"], "Q1 test cost at 5:1, XGBoost − logistic": point["cost_diff_5"],
       "Q3 missed per 1,000, 10:1 − 5:1": R3.loc[10, "missed_per_1000"] - R3.loc[5, "missed_per_1000"],
       "Q3 missed per 1,000, 2:1 − 5:1": R3.loc[2, "missed_per_1000"] - R3.loc[5, "missed_per_1000"]}
pts.update({f"Q5 {a} {r.upper()}, {PAIRS[(a, r)][0]} − {PAIRS[(a, r)][1]}": M["test"]["disparity"][a][r]["gap"] for a, r in PAIRS})
H = pd.DataFrame({"estimate": pts, "ci_lo": {k: np.percentile(v, 2.5) for k, v in tests.items()},
                  "ci_hi": {k: np.percentile(v, 97.5) for k, v in tests.items()}, "p": {k: bp(v) for k, v in tests.items()}})
order = H["p"].sort_values().index                                    # Holm step-down
adj, run = {}, 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * H.loc[k, "p"])); adj[k] = run
H["p_holm"] = pd.Series(adj)
H["significant"] = H["p_holm"] < 0.05
display(H.round(4))
for a, r in PAIRS:                                                     # same intervals as Phase 5 (same draws)
    assert np.allclose(ci(f"{a}.{r}"), M["test"]["disparity"][a][r]["ci"], atol=1e-4)
# %% [markdown]
# ## Q2. Calibration by risk range on the test set (Wilson intervals per bin)
# %%
cal = pd.DataFrame(M["test"]["calibration"])
cal["k"] = (cal["rate"] * cal["n"]).round().astype(int)
cal["lo"], cal["hi"] = wilson(cal["k"], cal["n"])
cal["outside"] = (cal["mean_p"] < cal["lo"]) | (cal["mean_p"] > cal["hi"])
display(cal.round(4))
worst = cal.loc[cal["gap"].idxmax()]
fig, ax = new_fig(h=3.8)
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
ax.errorbar(cal["mean_p"], cal["rate"], yerr=[cal["rate"] - cal["lo"], cal["hi"] - cal["rate"]], fmt="o", color=BRAND, capsize=2.5)
for _, r in cal[cal["outside"]].iterrows():
    ax.plot(r["mean_p"], r["rate"], "o", color=ACCENT, ms=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("mean predicted probability (10 equal-frequency bins, 600 clients each)")
ax.set_ylabel("observed default rate"); clean_axes(ax, "both")
headline(fig, f"Calibration holds on the test set: gap {M['test']['metrics']['lr']['calib_gap'] * 100:.1f} pp; "
         f"{int(cal['outside'].sum())} of 10 bins miss their 95% interval (0.5 expected by chance)",
         "Observed default rate vs mean prediction per bin, calibrated logistic regression, 6,000 test clients, 95% Wilson intervals")
footnote(fig, f"Largest bin gap {worst['gap'] * 100:.1f} pp at a mean prediction of {worst['mean_p']:.0%}. Gold = bin whose interval excludes its mean prediction. One cohort (2005).")
print(save(fig, "ds/04_test_calibration"))
# %% [markdown]
# ## Q3 chart: review volume and missed defaults by cost ratio
# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
fig.subplots_adjust(top=0.64, bottom=0.16, wspace=0.35, left=0.1)
for ax, key, name, c in [(axes[0], "flags", "clients flagged per 1,000", BRAND), (axes[1], "missed", "defaults missed per 1,000", ACCENT)]:
    v = R3[f"{key}_per_1000"].to_numpy()
    lo = [np.percentile(B[f"{key}_{r}"], 2.5) for r in (2, 5, 10)]; hi = [np.percentile(B[f"{key}_{r}"], 97.5) for r in (2, 5, 10)]
    lbl = [f"{r}:1 (t = {TH[('lr', r)]:.3f})" for r in (2, 5, 10)]
    ax.bar(lbl, v, color=c, yerr=[v - lo, np.array(hi) - v], capsize=3, ecolor=INK)
    for i, x in enumerate(v):
        ax.text(i, hi[i] + max(v) * 0.03, f"{x:.0f}", ha="center", fontsize=9)
    ax.set_title(name, fontsize=9.5, loc="left"); ax.set_ylim(0, max(hi) * 1.18); clean_axes(ax)
headline(fig, f"Raising the miss cost from 2:1 to 10:1 cuts missed defaults from {R3.loc[2, 'missed_per_1000']:.0f} to "
         f"{R3.loc[10, 'missed_per_1000']:.0f} per 1,000 but raises flags from {R3.loc[2, 'flags_per_1000']:.0f} to {R3.loc[10, 'flags_per_1000']:.0f}",
         "Test set, logistic regression; each threshold chosen out of fold for its ratio; 95% cluster-bootstrap intervals")
footnote(fig, "Cost ratios are illustrative (brief). A missed default costs r units, a false flag 1. One cohort (2005); not a lending decision.")
print(save(fig, "ds/05_cost_ratio"))
# %% [markdown]
# ## Sample sizes for the recommended tests
# %%
from scipy.stats import norm
def n_prop(p0, delta, alpha=0.05, power=0.8):
    """Per-arm n, two-sided, equal arms, arcsine effect size (same formula as viz_style.n_prop, without statsmodels)."""
    h = 2 * np.arcsin(np.sqrt(min(p0 + delta, 1))) - 2 * np.arcsin(np.sqrt(p0))
    return int(np.ceil(2 * ((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / abs(h)) ** 2))   # two groups: factor 2
assert 380 <= n_prop(0.4, 0.1) <= 400                                   # textbook value ≈ 385-388
flagged_rate = (yt & flags[5]).sum() / flags[5].sum()                   # default rate among flagged clients
n_pilot = n_prop(flagged_rate, -0.05)
share_oth = (grp["marital"] == "others").mean() * (~yt[grp["marital"] == "others"]).mean()
fpr_mar = M["test"]["disparity"]["marital"]["fpr"]
fpr_married = rate(yt[grp["marital"] == "married"], flags[5][grp["marital"] == "married"], np.ones((grp["marital"] == "married").sum()), "fpr")
n_shadow_grp = n_prop(fpr_married, 0.10)
n_shadow = n_shadow_grp / share_oth
print(f"flagged default rate {flagged_rate:.3f}; pilot n per arm {n_pilot:,.0f}; married FPR {fpr_married:.3f}; "
      f"non-defaulting 'others' per group {n_shadow_grp:,.0f} -> clients to score {n_shadow:,.0f}")
record("review", {"tests": {k: {"estimate": round(float(r.estimate), 4), "ci": [round(float(r.ci_lo), 4), round(float(r.ci_hi), 4)],
                                "p": round(float(r.p), 4), "p_holm": round(float(r.p_holm), 4), "significant": bool(r.significant)}
                            for k, r in H.iterrows()},
                  "cost_ratio": {str(r): {k: round(float(v), 4) for k, v in R3.loc[r].items()} for r in (2, 5, 10)},
                  "cost_ratio_ci": {f"{k}_{r}": ci(f"{k}_{r}") for k in ("flags", "missed", "cost") for r in (2, 5, 10)},
                  "calibration_bins_outside": int(cal["outside"].sum()), "calibration_worst_bin": {"mean_p": round(float(worst["mean_p"]), 4), "gap": round(float(worst["gap"]), 4)},
                  "sample_sizes": {"flagged_default_rate": round(float(flagged_rate), 4), "pilot_per_arm": int(np.ceil(n_pilot)),
                                   "married_fpr": round(float(fpr_married), 4), "others_nondefaulters_needed": int(np.ceil(n_shadow_grp)),
                                   "others_share_nondefaulting": round(float(share_oth), 5), "shadow_clients": int(np.ceil(n_shadow))}})
