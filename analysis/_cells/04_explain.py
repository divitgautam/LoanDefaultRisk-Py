# %% [markdown]
# # 04 · Explanations (Phase 6)
# The chosen model is logistic regression, so SHAP is exact and linear: shap's LinearExplainer on the log-odds
# (independent masker, all 24,000 development rows as background), with the one-hot columns summed back to the 26 source
# features. Explained on development rows; no real row is shown. **SHAP describes the model, not causes.**
# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import joblib, shap
from scipy import sparse
from IPython.display import display
from _setup import *
from data_io import *
from features import FEATURES, PAY, add_utilisation
from evaluate import fit_sigmoid
from results import record
MODELS = Path.cwd().parent / "models"
model = joblib.load(MODELS / "final_logistic.joblib")
oof = pd.read_csv(MODELS / "oof.csv")
cal = fit_sigmoid(oof["lr"], oof["default"])          # the Phase 5 calibrator (monotone)
T5 = 0.145
d = credit()
dev = d[d["split"] == "dev"].reset_index(drop=True)
X = dev[FEATURES]
CAVEAT = "SHAP describes the model, not causes."
SRC = "Source: UCI 350 (Yeh 2009, CC BY 4.0), development split, n = 24,000. "
# %% [markdown]
# ## 1. SHAP values, summed back to source features
# %%
pre, lr = model.named_steps["pre"], model.named_steps["lr"]
def dense(z):
    return z.toarray() if sparse.issparse(z) else np.asarray(z)
Z = dense(pre.transform(X))
src = []                                               # source feature of every encoded column, in output order
for name, tr, cols in pre.transformers_:
    if name in ("pay", "edu"):
        oh = tr.named_steps["oh"] if name == "pay" else tr
        for c, cats in zip(cols, oh.categories_):
            src += [c] * len(cats)
    elif name in ("amt", "util"):
        src += list(cols)
assert len(src) == Z.shape[1]
ex = shap.LinearExplainer(lr, shap.maskers.Independent(Z, max_samples=len(Z)))   # default subsamples 100 rows
phi_enc = ex.shap_values(Z)
manual = lr.coef_[0] * (Z - Z.mean(0))
assert np.abs(phi_enc - manual).max() < 1e-8                         # LinearExplainer = w·(z − mean z)
logodds = model.decision_function(X)
assert np.abs(phi_enc.sum(1) + ex.expected_value - logodds).max() < 1e-8   # additivity
idx = {f: [i for i, s in enumerate(src) if s == f] for f in FEATURES}
phi = pd.DataFrame({f: phi_enc[:, idx[f]].sum(1) for f in FEATURES})
MON = {"SEP": "Sep", "AUG": "Aug", "JUL": "Jul", "JUN": "Jun", "MAY": "May", "APR": "Apr"}
def label(f):
    for p, k in [("PAYAMT_", "amount paid"), ("PAY_", "repayment status"), ("BILL_", "bill"), ("UTIL_", "utilisation")]:
        if f.startswith(p):
            return f"{k}, {MON[f[len(p):]]}"
    return {"LIMIT_BAL": "credit limit", "EDUCATION": "education"}[f]
imp = phi.abs().mean().sort_values(ascending=False)
fam = imp.groupby(lambda f: f.split("_")[0] if "_" in f and f != "LIMIT_BAL" else f).sum()
share_pay = fam["PAY"] / imp.sum()
display(imp.round(4).to_frame("mean |SHAP| (log-odds)"))
record("explain", {"method": "LinearExplainer, log-odds, encoded columns summed to source features",
                   "base_logodds": round(float(ex.expected_value), 4),
                   "mean_abs_shap": {k: round(float(v), 4) for k, v in imp.items()},
                   "share_repayment_status": round(float(share_pay), 4)})
# %% [markdown]
# ## 2. Global importance
# %%
top = imp.head(12)
fig, ax = new_fig(h=4.2, left=0.24)
bar_h(ax, [label(f) for f in top.index], top.to_numpy(), fmt=lambda v: f"{v:.2f}",
      highlight=[i for i, f in enumerate(top.index) if f.startswith("PAY_")])
assert top.index[0] == "PAY_SEP"
headline(fig, f"September repayment status drives the model; the six repayment-status features carry {share_pay:.0%} of all attribution",
         "Mean absolute SHAP value per source feature (log-odds), top 12 of 26, logistic regression")
footnote(fig, SRC + "Gold: repayment-status features. " + CAVEAT)
print(save(fig, "explain/01_importance"))
# %% [markdown]
# ## 3. Beeswarm (2,000-row sample)
# %%
rng = np.random.default_rng(42)
s = rng.choice(len(dev), 2000, replace=False)
E = shap.Explanation(values=phi.to_numpy()[s], base_values=np.full(len(s), ex.expected_value),
                     data=X.to_numpy()[s], feature_names=[label(f) for f in FEATURES])
fig, ax = new_fig(h=4.6, left=0.24)
shap.plots.beeswarm(E, max_display=10, ax=ax, show=False, plot_size=None, color=plt.get_cmap("RdBu_r"),
                    color_bar_label="feature value (low → high)")
ax.set_xlabel("SHAP value (log-odds; right = higher default risk)")
headline(fig, "Being two or more months late in September pushes risk up sharply; large recent payments pull it down",
         "SHAP value per client and feature, 2,000 random development rows, top 10 features; colour = feature value")
footnote(fig, SRC + "One-hot columns are summed to their source feature. " + CAVEAT)
print(save(fig, "explain/02_beeswarm"))
# %% [markdown]
# ## 4. Dependence: September repayment status and utilisation
# %%
ps = dev["PAY_SEP"].clip(upper=3)
dep = phi["PAY_SEP"].groupby(ps).mean()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
fig.subplots_adjust(top=0.68, bottom=0.2, wspace=0.3)
ax = axes[0]
ax.bar([str(v) if v < 3 else "3+" for v in dep.index], dep.to_numpy(), color=[ACCENT if v >= 1 else BRAND for v in dep.index])
for i, v in enumerate(dep.to_numpy()):
    ax.text(i, v + (0.05 if v >= 0 else -0.05), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
ax.set_ylim(-0.8, dep.max() + 0.3); ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("PAY_SEP code (−2, 0 undocumented)"); ax.set_ylabel("SHAP, log-odds"); clean_axes(ax)
ax = axes[1]
u = dev["UTIL_SEP"]
ax.scatter(u.clip(-0.2, 1.5)[s], phi["UTIL_SEP"][s], s=6, alpha=0.4, color=BRAND)
ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("UTIL_SEP (clipped to −20%…150%)"); clean_axes(ax)
assert dep[2] > 1.0 and dep.loc[[-2, -1, 0]].max() < 0.5
slope = np.polyfit(u, phi["UTIL_SEP"], 1)[0]
headline(fig, f"Two months late in September adds {dep[2]:+.2f} log-odds vs the average client; utilisation adds a small straight-line effect ({slope:+.2f} per 100% used)",
         "Left: mean SHAP of PAY_SEP by code. Right: SHAP of UTIL_SEP per client (2,000-row sample); logistic, so the shape is a line")
footnote(fig, SRC + "Utilisation also enters through the bills and limit; this panel shows its own column only. " + CAVEAT)
print(save(fig, "explain/03_dependence"))
record("explain.dependence", {"pay_sep_mean_shap": {str(k): round(float(v), 4) for k, v in dep.items()},
                              "util_sep_slope_per_1": round(float(slope), 4)})
# %% [markdown]
# ## 5. Three fictional profiles (low, near-threshold, high risk)
# Each profile takes, within its risk band of calibrated OOF probability, the median of every amount (rounded to NT$1,000),
# the modal six-month repayment pattern and the modal education code; utilisation is recomputed from those amounts.
# The profiles are checked not to match any real row.
# %%
p_oof = cal(oof["lr"].to_numpy())
bands = {"low risk": p_oof < 0.08, "near threshold": (p_oof >= 0.13) & (p_oof < 0.16), "high risk": p_oof >= 0.5}
AMT = ["LIMIT_BAL"] + [c for c in FEATURES if c.startswith(("BILL_", "PAYAMT_"))]
prof = []
for name, m in bands.items():
    b = dev[m]
    row = {c: float(np.round(b[c].median(), -3)) for c in AMT}
    row.update(dict(zip(PAY, b[PAY].value_counts().index[0])))
    row["EDUCATION"] = int(b["EDUCATION"].mode()[0])
    prof.append(dict(row, band=name, n_band=int(m.sum())))
P = add_utilisation(pd.DataFrame(prof))
assert not X.merge(P[FEATURES], how="inner").shape[0], "a fictional profile matches a real row"
P["p"] = cal(model.predict_proba(P[FEATURES])[:, 1])
Zp = dense(pre.transform(P[FEATURES]))
phip = pd.DataFrame({f: (lr.coef_[0] * (Zp - Z.mean(0)))[:, idx[f]].sum(1) for f in FEATURES})
display(P[["band", "n_band", "p", "LIMIT_BAL"] + PAY + ["UTIL_SEP"]].round(3))
fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), sharex=True)
fig.subplots_adjust(top=0.66, bottom=0.12, left=0.13, wspace=0.75)
for ax, (i, r) in zip(axes, P.iterrows()):
    c = phip.loc[i]
    t6 = c.reindex(c.abs().sort_values(ascending=False).index[:6])
    ax.barh([label(f) for f in t6.index][::-1], t6.to_numpy()[::-1], color=[ACCENT if v > 0 else BRAND for v in t6.to_numpy()[::-1]])
    ax.axvline(0, color=GREY, lw=0.8)
    pays = " ".join(str(int(r[k])) for k in PAY)
    ax.set_title(f"{r['band']}: p = {r['p']:.0%}\nlimit {r['LIMIT_BAL']:,.0f}, PAY Sep→Apr: {pays}", fontsize=9, loc="left")
    ax.tick_params(labelsize=8); clean_axes(ax)
assert P["p"].iloc[0] < T5 < P["p"].iloc[2]
headline(fig, f"Three fictional clients: {P['p'].iloc[0]:.0%}, {P['p'].iloc[1]:.0%} and {P['p'].iloc[2]:.0%} predicted risk against the {T5} review threshold",
         "Top six SHAP contributions (log-odds) per profile; gold raises risk, blue lowers it. Profiles are built from band medians, not real rows")
footnote(fig, SRC + "Risk bands on calibrated out-of-fold probability: < 8%, 13–16%, ≥ 50%. " + CAVEAT)
print(save(fig, "explain/04_fictional_profiles"))
record("explain.profiles", {r["band"]: {"p": round(float(r["p"]), 4), "limit": r["LIMIT_BAL"],
                            "pay": [int(r[k]) for k in PAY], "band_rows": r["n_band"]} for _, r in P.iterrows()})
