# %% [markdown]
# # 03 · Models (Phase 5)
# Out-of-fold (OOF) scores come from `_build/train.py` (nested, grouped tuning on the 24,000 development rows; see its
# docstring). This notebook calibrates them, picks the threshold and the model, runs the pre-seal gate, and only then scores
# the sealed test set once. Rules: docs/PLAN.md §5. Bootstrap: 2,000 resamples of duplicate-profile clusters, paired across
# models, thresholds fixed.
# %%
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import joblib
from IPython.display import display
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from _setup import *
from data_io import *
from features import FEATURES
from metrics import calib_gap, calib_table, cost
from evaluate import (best_threshold, cluster_weights, cost_w, crossfit_sigmoid, disparity, fit_sigmoid, GRID)
from results import record
MODELS = Path.cwd().parent / "models"
oof = pd.read_csv(MODELS / "oof.csv")
log = json.loads((MODELS / "train_log.json").read_text(encoding="utf-8"))
d = credit()
dev = d[d["split"] == "dev"].reset_index(drop=True)
assert len(oof) == len(dev) == 24_000 and (oof["default"].to_numpy() == dev["default"].to_numpy()).all()
y = oof["default"].to_numpy().astype(bool)
NAMES = {"lr": "logistic regression", "xgb": "XGBoost"}
record("models.hyperparameters", {"logistic_C": log["final"]["C"], "xgboost": log["final"]["xgb"],
                                  "outer_folds": [{"C": f["C"], "xgb_depth": f["xgb"]["max_depth"], "xgb_trees": f["xgb"]["n_estimators"]} for f in log["outer"]]})
print("final:", log["final"])
# %% [markdown]
# ## 1. Ranking and calibration out of fold
# Sigmoid (Platt) calibration is cross-fitted: fold k is calibrated by a sigmoid fitted on the other four folds' OOF scores.
# Isotonic is used only if the sigmoid leaves a 10-bin gap above 3 pp.
# %%
cal = {}
for m in NAMES:
    cal[m] = crossfit_sigmoid(oof[m], y, oof["fold"])
    if calib_gap(y, cal[m]) > 0.03:
        raise SystemExit(f"{m}: sigmoid gap above 3 pp; PLAN §5 says switch to isotonic, which is not built yet")
S = pd.DataFrame({m: {"roc_auc": roc_auc_score(y, cal[m]), "avg_precision": average_precision_score(y, cal[m]),
                      "brier": brier_score_loss(y, cal[m]), "calib_gap_raw": calib_gap(y, oof[m]),
                      "calib_gap": calib_gap(y, cal[m])} for m in NAMES}).T
S["prevalence"] = y.mean()
display(S.round(4))
# %% [markdown]
# ## 2. Threshold at 5:1 (and 2:1, 10:1)
# %%
T = {}
for m in NAMES:
    for r in (2, 5, 10):
        t, c = best_threshold(y, cal[m], r)
        T[(m, r)] = {"threshold": t, "cost": c, "flags_per_1000": 1000 * (cal[m] >= t).mean(),
                     "missed_per_1000": 1000 * (y & (cal[m] < t)).mean()}
TT = pd.DataFrame(T).T
TT.index.names = ["model", "ratio"]
base = {r: {"flag_all": cost(y, np.ones_like(y), r), "flag_none": cost(y, np.zeros_like(y), r)} for r in (2, 5, 10)}
display(TT.round(4)); print("baselines (OOF):", {r: {k: round(v, 4) for k, v in b.items()} for r, b in base.items()})
# %% [markdown]
# ## 3. Model choice: logistic regression unless XGBoost is cheaper (CI below 0) and its Brier is within 0.005
# %%
cl = oof["dup_group"].to_numpy()
t_lr, t_xgb = T[("lr", 5)]["threshold"], T[("xgb", 5)]["threshold"]
diff, dauc = [], []
for w in cluster_weights(cl):
    diff.append(cost_w(y, cal["xgb"] >= t_xgb, 5, w) - cost_w(y, cal["lr"] >= t_lr, 5, w))
    dauc.append(roc_auc_score(y, cal["xgb"], sample_weight=w) - roc_auc_score(y, cal["lr"], sample_weight=w))
d_cost = T[("xgb", 5)]["cost"] - T[("lr", 5)]["cost"]
ci_cost, ci_auc = np.percentile(diff, [2.5, 97.5]), np.percentile(dauc, [2.5, 97.5])
d_brier = S.loc["xgb", "brier"] - S.loc["lr", "brier"]
choose_xgb = bool(ci_cost[1] < 0 and abs(d_brier) <= 0.005)
CH = "xgb" if choose_xgb else "lr"
t5 = T[(CH, 5)]["threshold"]
print(f"OOF cost XGB − LR = {d_cost:+.4f} (95% CI {ci_cost[0]:+.4f} to {ci_cost[1]:+.4f}); Brier diff {d_brier:+.4f}; "
      f"AUC diff {S.loc['xgb', 'roc_auc'] - S.loc['lr', 'roc_auc']:+.4f} (CI {ci_auc[0]:+.4f} to {ci_auc[1]:+.4f}) -> chosen: {NAMES[CH]}, t = {t5}")
record("models.oof", {"metrics": S.round(5).to_dict(orient="index"),
                      "thresholds": {f"{m}_{r}": {k: round(float(v), 5) for k, v in T[(m, r)].items()} for (m, r) in T},
                      "baselines": {str(r): {k: round(v, 5) for k, v in b.items()} for r, b in base.items()},
                      "xgb_minus_lr": {"cost": round(d_cost, 5), "cost_ci": [round(float(x), 5) for x in ci_cost],
                                       "auc": round(float(S.loc["xgb", "roc_auc"] - S.loc["lr", "roc_auc"]), 5),
                                       "auc_ci": [round(float(x), 5) for x in ci_auc], "brier": round(float(d_brier), 5)},
                      "chosen": CH, "threshold": t5, "brief_start_1_6": round(1 / 6, 4)})
# %% [markdown]
# ## 4. Pre-seal gate (OOF): calibration gap ≤ 3 pp and the disparity rule
# %%
SEXL, MARL = {1: "male", 2: "female"}, {1: "married", 2: "single", 3: "others", 0: "unknown"}
def attrs(frame):
    return {"sex": frame["SEX"].map(SEXL).to_numpy(),
            "age_band": pd.cut(frame["AGE"], [0, 29, 44, 59, 200], labels=["<30", "30-44", "45-59", "60+"]).astype(str).to_numpy(),
            "marital": frame["MARRIAGE"].map(MARL).to_numpy()}
flag_oof = cal[CH] >= t5
gate_gap = calib_gap(y, cal[CH])
gate = {"calib_gap": round(gate_gap, 5), "calib_ok": bool(gate_gap <= 0.03)}
for a, gv in attrs(dev).items():
    tab, dis = disparity(y, flag_oof, gv, cl)
    gate[a] = {k: {**v, "gap": round(v["gap"], 4), "ci": [round(x, 4) for x in v["ci"]]} for k, v in dis.items()}
    print(a, {k: (v["high"], v["low"], round(v["gap"], 3), [round(x, 3) for x in v["ci"]], "FAIL" if v["fails"] else "ok") for k, v in dis.items()})
gate["passed"] = bool(gate["calib_ok"] and not any(gate[a][k]["fails"] for a in ["sex", "age_band", "marital"] for k in ["tpr", "fpr"]))
record("models.preseal", gate)
print("pre-seal gate:", "PASS" if gate["passed"] else "FAIL -> withhold (PLAN §5)")
# %% [markdown]
# ## 5. Charts: cost by threshold and OOF calibration
# %%
fig, ax = new_fig(h=3.8)
for m, c in [("lr", BRAND), ("xgb", ACCENT)]:
    ax.plot(GRID, [cost(y, cal[m] >= t) for t in GRID], color=c, lw=2, label=NAMES[m])
ax.axhline(base[5]["flag_all"], color=GREY, ls="--", lw=1); note(ax, 0.99, base[5]["flag_all"] + 0.02, "flag everyone", ha="right", fontsize=8.5)
ax.axhline(base[5]["flag_none"], color=GREY, ls=":", lw=1); note(ax, 0.99, base[5]["flag_none"] + 0.02, "flag no one", ha="right", fontsize=8.5)
ax.axvline(t5, color=INK, lw=1); note(ax, t5 - 0.01, 0.05, f"chosen t = {t5:.3f}", ha="right", fontsize=8.5)
ax.axvline(1 / 6, color=GREY, lw=0.8, ls="-."); note(ax, 1 / 6 + 0.01, 0.12, "1/6 (brief)", fontsize=8.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.25); ax.set_xlabel("review threshold (flag when calibrated p ≥ t)"); ax.set_ylabel("cost per client (5·FN + FP)/N")
ax.legend(frameon=False, loc="upper center"); clean_axes(ax)
best = T[(CH, 5)]["cost"]
headline(fig, f"At 5:1 the {NAMES[CH]} threshold {t5:.3f} costs {best:.3f} per client out of fold, vs {base[5]['flag_all']:.3f} for flagging everyone",
         "Out-of-fold review cost by threshold, 24,000 development rows, both models calibrated (sigmoid)")
footnote(fig, "Cost units: 5 per missed default, 1 per false flag (illustrative, from the brief). 1/6 is the brief's starting value for a calibrated score.")
print(save(fig, "ds/01_oof_cost_by_threshold"))
tab = calib_table(y, cal[CH])
fig, ax = new_fig(h=3.8)
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
lo, hi = wilson(tab["rate"] * tab["n"], tab["n"])
ax.errorbar(tab["mean_p"], tab["rate"], yerr=[tab["rate"] - lo, hi - tab["rate"]], fmt="o", color=BRAND, capsize=2.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("mean predicted probability (10 equal-frequency bins)"); ax.set_ylabel("observed default rate"); clean_axes(ax, "both")
headline(fig, f"Out of fold the calibrated {NAMES[CH]} is off by {gate_gap * 100:.1f} pp on average (limit 3 pp)",
         "Observed default rate vs mean prediction per bin, 95% Wilson intervals, 24,000 development rows")
footnote(fig, "Count-weighted mean absolute gap over 10 equal-frequency bins (analysis/metrics.py). Dashed line = perfect calibration.")
print(save(fig, "ds/02_oof_calibration"))
# %% [markdown]
# ## 6. The sealed test set (read once; model, threshold and calibrator are fixed above)
# Final models: one base model per family refit on all development rows (`_build/train.py`); calibrator: sigmoid fitted on
# all OOF scores of that model. Both models are scored so Q1 has a test answer; the decision uses the chosen model only.
# %%
test = d[d["split"] == "test"].reset_index(drop=True)
yt = test["default"].to_numpy().astype(bool)
final = {"lr": joblib.load(MODELS / "final_logistic.joblib"), "xgb": joblib.load(MODELS / "final_xgboost.joblib")}
pt = {m: fit_sigmoid(oof[m], y)(final[m].predict_proba(test[FEATURES])[:, 1]) for m in NAMES}
clt = test["dup_group"].to_numpy()
ft = pt[CH] >= t5
fa, fn_ = cost(yt, np.ones_like(yt)), cost(yt, np.zeros_like(yt))
c_test = cost(yt, ft)
bd, bauc, bmod = [], [], []
for w in cluster_weights(clt):
    bmod.append(cost_w(yt, ft, 5, w) - cost_w(yt, np.ones_like(yt), 5, w))
    bauc.append(roc_auc_score(yt, pt["xgb"], sample_weight=w) - roc_auc_score(yt, pt["lr"], sample_weight=w))
    bd.append(roc_auc_score(yt, pt[CH], sample_weight=w))
ci_vs_all, ci_auc_t, ci_auc_ch = (np.percentile(v, [2.5, 97.5]) for v in (bmod, bauc, bd))
tgap = calib_gap(yt, pt[CH])
TS = pd.DataFrame({m: {"roc_auc": roc_auc_score(yt, pt[m]), "avg_precision": average_precision_score(yt, pt[m]),
                       "brier": brier_score_loss(yt, pt[m]), "calib_gap": calib_gap(yt, pt[m])} for m in NAMES}).T
display(TS.round(4))
tdis = {}
for a, gv in attrs(test).items():
    tab_t, dis = disparity(yt, ft, gv, clt)
    tdis[a] = {k: {**v, "gap": round(v["gap"], 4), "ci": [round(x, 4) for x in v["ci"]]} for k, v in dis.items()}
leak_open = json.loads((Path.cwd().parent / "results" / "metrics.json").read_text(encoding="utf-8"))["audit"]["leakage"]["open_flags"]
rule = {"cost_below_flag_all_ci": bool(ci_vs_all[1] < 0), "cost_below_flag_none": bool(c_test < fn_),
        "no_open_leakage_flag": leak_open == 0, "calib_gap_ok": bool(tgap <= 0.03),
        "disparity_ok": not any(tdis[a][k]["fails"] for a in tdis for k in ["tpr", "fpr"]), "preseal_passed": gate["passed"]}
recommend = all(rule.values())
print(f"test: cost {c_test:.4f} vs flag-all {fa:.4f} (diff CI {ci_vs_all[0]:+.4f} to {ci_vs_all[1]:+.4f}) and flag-none {fn_:.4f}; "
      f"calibration gap {tgap * 100:.2f} pp -> {'DEMO RECOMMENDATION' if recommend else 'WITHHOLD'}")
print(rule)
record("test", {"rows": int(len(test)), "prevalence": round(float(yt.mean()), 5), "chosen": CH, "threshold": t5,
                "metrics": TS.round(5).to_dict(orient="index"), "auc_ci_chosen": [round(float(x), 4) for x in ci_auc_ch],
                "xgb_minus_lr_auc_ci": [round(float(x), 4) for x in ci_auc_t],
                "cost": round(c_test, 5), "flag_all": round(fa, 5), "flag_none": round(fn_, 5),
                "cost_minus_flag_all_ci": [round(float(x), 5) for x in ci_vs_all],
                "flags_per_1000": round(1000 * ft.mean(), 1), "missed_per_1000": round(1000 * (yt & ~ft).mean(), 1),
                "calibration": calib_table(yt, pt[CH]).round(5).reset_index().to_dict(orient="list"),
                "disparity": tdis, "withhold_rule": rule, "recommend": recommend})
# %%
fig, ax = new_fig(h=2.8, left=0.2)
bar_h(ax, [f"{NAMES[CH]}, t = {t5:.3f}", "flag everyone", "flag no one"], np.array([c_test, fa, fn_]), fmt=lambda v: f"{v:.3f}",
      highlight=[0], xerr=[np.array([c_test - (ci_vs_all[0] + fa), 0, 0]), np.array([(ci_vs_all[1] + fa) - c_test, 0, 0])])
headline(fig, f"On the sealed test set the model costs {c_test:.3f} per client vs {fa:.3f} for flagging everyone: "
         + ("a demo recommendation" if recommend else "withheld, because the pre-seal fairness gate failed" if not gate["passed"] else "withheld"),
         f"Review cost (5·FN + FP)/N on {len(test):,} test clients; interval: 95% cluster bootstrap of the difference to flag-everyone, shown on the model bar")
why = [f"{a} {k.upper()} {v['high']} vs {v['low']} {v['gap'] * 100:.1f} pp" for a in ["sex", "age_band", "marital"] for k, v in gate[a].items() if v["fails"]]
footnote(fig, (f"Pre-seal gate (out of fold): {'; '.join(why)}, above 10 pp with CI excluding 0. " if why else "") + f"Flags {1000 * ft.mean():.0f} and misses {1000 * (yt & ~ft).mean():.0f} defaults per 1,000 clients. Offline demonstration; one cohort (2005); not a lending decision.")
print(save(fig, "ds/03_test_cost"))
