# %% [markdown]
# # 05 · Fairness (Phase 7)
# Chosen model: logistic regression, review threshold t = 0.145 (Phase 5). Groups: recorded sex, age band and marital status,
# each on its own; these attributes are not model features. Point estimates come from fairlearn `MetricFrame`; intervals
# from the project's cluster bootstrap (2,000 resamples of duplicate-profile clusters, docs/PLAN.md §5), not MetricFrame's
# row bootstrap. Gaps compare the highest and the lowest non-sparse group on the point estimate (a fixed pair, so the
# interval can include 0). Shown on the test set and on out-of-fold (OOF) predictions, which the pre-seal gate used.
# %%
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import joblib
from IPython.display import display
from fairlearn.metrics import MetricFrame, count, selection_rate, true_positive_rate, false_positive_rate
from sklearn.metrics import roc_auc_score
from _setup import *
from data_io import *
from features import FEATURES, logistic_pipeline
from metrics import calib_gap
from evaluate import cluster_weights, crossfit_sigmoid, fit_sigmoid, SPARSE_ROWS, SPARSE_DEFAULTS
from results import record
MODELS, ROOT = Path.cwd().parent / "models", Path.cwd().parent
M = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
T5 = M["models"]["oof"]["threshold"]
oof = pd.read_csv(MODELS / "oof.csv")
d = credit()
dev = d[d["split"] == "dev"].reset_index(drop=True)
test = d[d["split"] == "test"].reset_index(drop=True)
model = joblib.load(MODELS / "final_logistic.joblib")
p_dev = crossfit_sigmoid(oof["lr"], oof["default"], oof["fold"])            # the OOF scores the gate used
p_test = fit_sigmoid(oof["lr"], oof["default"])(model.predict_proba(test[FEATURES])[:, 1])
SEXL, MARL = {1: "male", 2: "female"}, {1: "married", 2: "single", 3: "others", 0: "unknown"}
ORDER = {"sex": ["male", "female"], "age_band": ["<30", "30-44", "45-59", "60+"], "marital": ["married", "single", "others", "unknown"]}
def attrs(f):
    return {"sex": f["SEX"].map(SEXL).to_numpy(),
            "age_band": pd.cut(f["AGE"], [0, 29, 44, 59, 200], labels=ORDER["age_band"]).astype(str).to_numpy(),
            "marital": f["MARRIAGE"].map(MARL).to_numpy()}
SETS = {"test": (test["default"].to_numpy().astype(bool), p_test, test["dup_group"].to_numpy(), attrs(test)),
        "oof": (dev["default"].to_numpy().astype(bool), p_dev, dev["dup_group"].to_numpy(), attrs(dev))}
RATES = ["selection", "tpr", "fpr"]
# %% [markdown]
# ## 1. Group tables with cluster-bootstrap intervals
# %%
def calib_metric(y, p):
    return calib_gap(y, p) if len(y) >= 10 else np.nan

def boot_rates(y, flag, codes, k, clusters):
    """(n_boot, k) arrays of selection rate, TPR and FPR per group under each cluster-resample weight vector."""
    out = {r: [] for r in RATES}
    for w in cluster_weights(clusters):
        n, pos = np.bincount(codes, w, k), np.bincount(codes, w * y, k)
        sel, tp = np.bincount(codes, w * flag, k), np.bincount(codes, w * (y & flag), k)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["selection"].append(sel / n); out["tpr"].append(tp / pos); out["fpr"].append((sel - tp) / (n - pos))
    return {r: np.array(v) for r, v in out.items()}

TAB, GAP = {}, {}
for s, (y, p, cl, A) in SETS.items():
    flag = p >= T5
    for a, g in A.items():
        mf = MetricFrame(metrics={"count": count, "defaults": lambda yt, yp: int(np.sum(yt)), "selection": selection_rate,
                                  "tpr": true_positive_rate, "fpr": false_positive_rate},
                         y_true=y, y_pred=flag, sensitive_features=g)
        t = mf.by_group.reindex([o for o in ORDER[a] if o in set(g)])
        t["calib_gap"] = pd.Series({grp: calib_metric(y[g == grp], p[g == grp]) for grp in t.index})
        t["sparse"] = (t["count"] < SPARSE_ROWS) | (t["defaults"] < SPARSE_DEFAULTS)
        codes = pd.Categorical(g, categories=list(t.index)).codes
        B = boot_rates(y, flag, codes, len(t), cl)
        for r in RATES:
            lo, hi = np.nanpercentile(B[r], [2.5, 97.5], axis=0)
            t[f"{r}_lo"], t[f"{r}_hi"] = lo, hi
        ok = [i for i, grp in enumerate(t.index) if not t.loc[grp, "sparse"]]
        for r in RATES:
            v = t[r].astype(float).to_numpy()
            hi_i = max(ok, key=lambda i: v[i]); lo_i = min(ok, key=lambda i: v[i])
            diff = B[r][:, hi_i] - B[r][:, lo_i]
            ci = np.nanpercentile(diff, [2.5, 97.5])
            GAP[(s, a, r)] = {"high": t.index[hi_i], "low": t.index[lo_i], "gap": v[hi_i] - v[lo_i], "ci": ci,
                              "fails": bool(r != "selection" and v[hi_i] - v[lo_i] > 0.10 and ci[0] > 0)}
        TAB[(s, a)] = t
        show = t.copy()
        for r in ["tpr", "fpr"]:
            show[r] = show[r].map(lambda v: "undefined" if pd.isna(v) else round(v, 4))
        print(f"{s} · {a}"); display(show.round(4))
G = pd.DataFrame(GAP).T
G.index.names = ["set", "attribute", "rate"]
display(G)
# the same pairs, gaps and intervals as the Phase 5 rule (results/metrics.json)
for s, key in [("oof", M["models"]["preseal"]), ("test", M["test"]["disparity"])]:
    for a in ORDER:
        for r in ["tpr", "fpr"]:
            g0, g1 = key[a][r], GAP[(s, a, r)]
            assert (g0["high"], g0["low"]) == (g1["high"], g1["low"]) and abs(g0["gap"] - g1["gap"]) < 1e-4
            assert np.allclose(g0["ci"], g1["ci"], atol=1e-4) and g0["fails"] == g1["fails"]
fails = [k for k, v in GAP.items() if v["fails"]]
print("disparity rule failures:", fails)
assert fails == [("oof", "marital", "fpr")]
record("fairness", {"threshold": T5, "groups": {f"{s}.{a}": TAB[(s, a)].assign(sparse=TAB[(s, a)]["sparse"].astype(bool)).round(5)
                                                 .reset_index(names="group").to_dict(orient="records") for (s, a) in TAB},
                    "gaps": {f"{s}.{a}.{r}": {"high": v["high"], "low": v["low"], "gap": round(float(v["gap"]), 4),
                                              "ci": [round(float(x), 4) for x in v["ci"]], "fails": v["fails"]}
                             for (s, a, r), v in GAP.items()},
                    "rule_failures": [".".join(k) for k in fails]})
# %% [markdown]
# ## 2. Proxy check (descriptive, no gate)
# Can the 26 model features predict each protected attribute? A logistic model per attribute, fitted on development rows,
# scored on the test set; one-vs-rest macro ROC-AUC (0.5 = no signal).
# %%
PX = {}
for a in ORDER:
    ytr, yte = attrs(dev)[a], attrs(test)[a]
    m = logistic_pipeline(C=1).fit(dev[FEATURES], ytr)
    pr = m.predict_proba(test[FEATURES])
    PX[a] = (roc_auc_score(yte == m.classes_[1], pr[:, 1]) if len(m.classes_) == 2
             else roc_auc_score(yte, pr, multi_class="ovr", average="macro", labels=m.classes_))
print({a: round(v, 3) for a, v in PX.items()})
record("fairness.proxy_auc", {a: round(float(v), 4) for a, v in PX.items()})
# %% [markdown]
# ## 3. Charts
# %%
LAB = {"sex": "sex", "age_band": "age band", "marital": "marital status"}
rows = [(a, grp) for a in ORDER for grp in TAB[("test", a)].index]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
fig.subplots_adjust(top=0.74, bottom=0.14, left=0.2, wspace=0.08)
yy = np.arange(len(rows))[::-1]
for ax, r, name in [(axes[0], "tpr", "true-positive rate (defaulters flagged)"), (axes[1], "fpr", "false-positive rate (non-defaulters flagged)")]:
    for yi, (a, grp) in zip(yy, rows):
        t = TAB[("test", a)].loc[grp]
        c = GREY if t["sparse"] else BRAND
        if pd.notna(t[r]):
            ax.errorbar(t[r], yi, xerr=[[t[r] - t[f"{r}_lo"]], [t[f"{r}_hi"] - t[r]]], fmt="o", color=c, mfc=c if not t["sparse"] else "white", capsize=2.5)
            ax.text(t[f"{r}_hi"] + 0.015, yi, f"{t[r]:.0%}", va="center", fontsize=8, color=INK)
        else:
            ax.text(0.5, yi, "undefined", va="center", fontsize=8, color=GREY)
    ax.set_xlim(0, 1.05); ax.set_title(name, fontsize=9.5, loc="left"); clean_axes(ax)
axes[0].set_yticks(yy, [f"{LAB[a]}: {grp} (n = {int(TAB[('test', a)].loc[grp, 'count']):,})" for a, grp in rows])
tf = G.loc[("test", slice(None), ["tpr", "fpr"]), "gap"].astype(float)
headline(fig, f"On the test set no TPR or FPR gap reaches 10 pp (largest {tf.max() * 100:.1f} pp); the failure was out of fold",
         f"Rates by group at t = {T5} on 6,000 test clients, 95% cluster-bootstrap intervals; hollow grey = sparse (< 100 rows or < 20 defaults)")
footnote(fig, "Source: UCI 350 (Yeh 2009, CC BY 4.0). Protected attributes are not model features. The pre-seal gate failed on OOF FPR, marital others vs married (Phase 5).")
print(save(fig, "fairness/01_rates_by_group_test"))
# %%
keys = [(a, r) for a in ORDER for r in ["tpr", "fpr"]]
fig, ax = new_fig(h=4.0, left=0.3)
yk = np.arange(len(keys))[::-1]
for off, s, c in [(0.15, "oof", ACCENT), (-0.15, "test", BRAND)]:
    for yi, (a, r) in zip(yk, keys):
        v = GAP[(s, a, r)]
        ax.errorbar(v["gap"], yi + off, xerr=[[v["gap"] - v["ci"][0]], [v["ci"][1] - v["gap"]]], fmt="o", color=c, capsize=2.5,
                    label={"oof": "out of fold (pre-seal gate)", "test": "test set"}[s] if (a, r) == keys[0] else None)
ax.axvline(0.10, color=INK, ls="--", lw=1); note(ax, 0.102, len(keys) - 0.4, "10 pp limit", fontsize=8.5)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_yticks(yk, [f"{LAB[a]} {r.upper()}: {GAP[('oof', a, r)]['high']} vs {GAP[('oof', a, r)]['low']}" for a, r in keys])
ax.set_xlabel("gap, highest minus lowest non-sparse group (pairs from OOF; the test pair may differ)"); clean_axes(ax)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5)
v = GAP[("oof", "marital", "fpr")]
headline(fig, f"One gap breaks the rule: out of fold, 'others' are falsely flagged {v['gap'] * 100:.1f} pp more often than married clients",
         "TPR and FPR gaps per attribute with 95% cluster-bootstrap intervals; the rule fails above 10 pp when the interval excludes 0")
n_oth = (int(TAB[("oof", "marital")].loc["others", "count"]), int(TAB[("test", "marital")].loc["others", "count"]))
footnote(fig, f"Source: UCI 350 (Yeh 2009, CC BY 4.0). OOF = 24,000 development rows; test = 6,000 rows. 'others' has {n_oth[0]} development and {n_oth[1]} test rows.")
print(save(fig, "fairness/02_gaps"))
# %%
fig, ax = new_fig(h=2.6, left=0.2)
bar_h(ax, [LAB[a] for a in PX], np.array(list(PX.values())), fmt=lambda v: f"{v:.2f}", color=GREY)
ax.axvline(0.5, color=INK, ls="--", lw=1); ax.text(0.5, -0.65, " 0.5 = no signal", fontsize=8.5, color=INK)
hi_a, lo_a = max(PX, key=PX.get), min(PX, key=PX.get)
headline(fig, f"The model features predict {LAB[hi_a]} best (AUC {PX[hi_a]:.2f}) and {LAB[lo_a]} least (AUC {PX[lo_a]:.2f})",
         "Proxy check: ROC-AUC of a logistic model predicting each protected attribute from the 26 model features, test set (0.5 = no signal)")
footnote(fig, "Descriptive only, no gate. Macro one-vs-rest AUC for age band and marital status.")
print(save(fig, "fairness/03_proxy_auc"))
