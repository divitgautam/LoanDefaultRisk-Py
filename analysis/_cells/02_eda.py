# %% [markdown]
# # 02 · EDA (Phase 4)
# Development rows only (24,000); the sealed test set stays unseen. Five views (docs/PLAN.md §4): default rate by September
# repayment status, utilisation and limit by outcome, how alike the six bill months are, and default rate by protected group
# (descriptive only: these attributes are never model features). Every headline number is asserted before it is drawn.
# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from IPython.display import display
from _setup import *
from data_io import *
from features import BILL
from results import record
d = credit()
dev = d[d["split"] == "dev"].copy()
assert len(dev) == 24_000
N = f"development rows, n = {len(dev):,}"
SRC = "Source: UCI 350 (Yeh 2009, CC BY 4.0), development split."
# %% [markdown]
# ## 1. Default rate by September repayment status
# %%
lab = {-2: "−2 (undocumented)", -1: "−1 paid duly", 0: "0 (undocumented)", 1: "1 month late", 2: "2 months late", 3: "3+ months late"}
dev["pay_sep_grp"] = dev["PAY_SEP"].clip(upper=3)
g = dev.groupby("pay_sep_grp")["default"].agg(n="size", k="sum")
g["rate"] = g.k / g.n
g["lo"], g["hi"] = wilson(g.k, g.n)
display(g)
r_ok = g.loc[[-2, -1, 0], "rate"]
r_late2 = dev.loc[dev.PAY_SEP >= 2, "default"].mean()
assert r_late2 > 0.6 and r_ok.max() < 0.2
fig, ax = new_fig(h=3.4, left=0.24)
bar_h(ax, [f"{lab[i]}  (n = {n:,})" for i, n in g.n.items()], g.rate.to_numpy(), xerr=[(g.rate - g.lo).to_numpy(), (g.hi - g.rate).to_numpy()],
      fmt=lambda v: f"{v:.0%}", highlight=[i for i, k in enumerate(g.index) if k >= 2])
headline(fig, f"Clients two or more months late in September default {r_late2:.0%} of the time; on-time codes stay at {r_ok.min():.0%}–{r_ok.max():.0%}",
         f"Next-month default rate by September repayment status (PAY_SEP), 95% Wilson intervals, {N}")
footnote(fig, SRC + " Codes −2 and 0 are undocumented and kept as their own categories (docs/audit.md).")
print(save(fig, "eda/01_default_by_pay_sep"))
record("eda.pay_sep_late2_rate", round(float(r_late2), 4))
# %% [markdown]
# ## 2. September utilisation by outcome
# %%
u = dev["UTIL_SEP"]
med = dev.groupby("default")["UTIL_SEP"].median()
bins = np.linspace(-0.1, 1.2, 40)
fig, ax = new_fig(h=3.6)
for y, c, name in [(0, BRAND, "no default"), (1, ACCENT, "default")]:
    ax.hist(u[dev.default == y].clip(-0.1, 1.2), bins=bins, density=True, histtype="step", lw=2, color=c)
    ax.axvline(med[y], color=c, lw=1, ls="--")
    note(ax, med[y], ax.get_ylim()[1] * (0.92 if y else 0.80), f" median {name} {med[y]:.0%}", color=c, fontsize=8.5)
ax.set_xlabel("September bill ÷ credit limit (clipped to −10%…120%)"); ax.set_ylabel("density"); clean_axes(ax)
assert med[1] > med[0]
headline(fig, f"Defaulters use more of their limit: median September utilisation {med[1]:.0%} vs {med[0]:.0%}",
         f"Distribution of UTIL_SEP by next-month outcome, {N}")
footnote(fig, SRC + f" {(u > 1).mean():.1%} of rows exceed their limit; {(u < 0).mean():.1%} carry a negative bill (credit balance).")
print(save(fig, "eda/02_utilisation_by_outcome"))
# %% [markdown]
# ## 3. Credit limit by outcome
# %%
lm = dev.groupby("default")["LIMIT_BAL"].median()
fig, ax = new_fig(h=3.4)
lb = np.logspace(np.log10(dev.LIMIT_BAL.min()), np.log10(dev.LIMIT_BAL.max()), 35)
for y, c in [(0, BRAND), (1, ACCENT)]:
    ax.hist(dev.loc[dev.default == y, "LIMIT_BAL"], bins=lb, density=True, histtype="step", lw=2, color=c)
    ax.axvline(lm[y], color=c, lw=1, ls="--")
ax.set_xscale("log"); ax.set_xlabel(r"credit limit (NT\$, log scale)"); clean_axes(ax); ax.set_yticks([]); ax.set_ylabel("share of clients")
from matplotlib.ticker import FuncFormatter, FixedLocator
ax.xaxis.set_major_locator(FixedLocator([10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.minorticks_off()
note(ax, lm[0], ax.get_ylim()[1] * 0.9, f" median no default {lm[0]:,.0f}", color=BRAND, fontsize=8.5)
note(ax, lm[1], ax.get_ylim()[1] * 0.78, f" median default {lm[1]:,.0f}", color=DKACCENT, fontsize=8.5, ha="right")
assert lm[1] < lm[0]
headline(fig, rf"Defaulters hold lower limits: median NT\$ {lm[1]:,.0f} vs NT\$ {lm[0]:,.0f}",
         f"Distribution of LIMIT_BAL by next-month outcome (blue: no default, gold: default), {N}")
footnote(fig, SRC + " The limit is set by the bank, so it partly reflects the bank's own risk view; it is also proxy-checked in Phase 7.")
print(save(fig, "eda/03_limit_by_outcome"))
# %% [markdown]
# ## 4. How alike are the six bill months?
# %%
C = dev[BILL].corr()
C.index = C.columns = [c.replace("BILL_", "") for c in BILL]
off = C.where(~np.eye(6, dtype=bool)).stack()
fig, ax = new_fig(h=3.8, left=0.12)
heat(ax, C, fmt="{:.2f}", vmin=0.5, vmax=1, cbar_label="Pearson r")
assert off.min() > 0.7
headline(fig, f"Bill amounts move together: every pair of months correlates at r ≥ {off.min():.2f}, neighbours up to {off.max():.2f}",
         f"Pearson correlation of BILL_SEP … BILL_APR, {N}")
footnote(fig, SRC + " Strong collinearity: logistic coefficients on single bill months are not read individually; L2 shrinkage handles it.")
print(save(fig, "eda/04_bill_correlation"))
# %% [markdown]
# ## 5. Default rate by protected group (descriptive only)
# %%
SEXL, MARL = {1: "male", 2: "female"}, {1: "married", 2: "single", 3: "others", 0: "unknown"}
dev["age_band"] = pd.cut(dev.AGE, [0, 29, 44, 59, 200], labels=["<30", "30-44", "45-59", "60+"])
rows = []
for attr, col, m in [("sex", "SEX", SEXL), ("age", "age_band", None), ("marital", "MARRIAGE", MARL)]:
    for v, x in sorted(dev.groupby(col, observed=True)["default"], key=lambda vx: list(m).index(vx[0]) if m else 0):
        rows.append((f"{attr}: {m[v] if m else v}", len(x), int(x.sum())))
G = pd.DataFrame(rows, columns=["group", "n", "k"])
G["rate"] = G.k / G.n
G["lo"], G["hi"] = wilson(G.k, G.n)
G["is_sparse"] = (G.n < 100) | (G.k < 20)
display(G)
male, female = G.set_index("group").loc[["sex: male", "sex: female"], "rate"]
fig, ax = new_fig(h=4.0, left=0.22)
bar_h(ax, [f"{g}{' (sparse)' if s else ''}  (n = {n:,})" for g, n, s in zip(G.group, G.n, G.is_sparse)], G.rate.to_numpy(),
      xerr=[(G.rate - G.lo).to_numpy(), (G.hi - G.rate).to_numpy()], fmt=lambda v: f"{v:.0%}", color=GREY)
headline(fig, f"Default rates differ by group before any model: men {male:.1%} vs women {female:.1%}",
         f"Next-month default rate by recorded sex, age band and marital status, 95% Wilson intervals, {N}")
footnote(fig, SRC + " Descriptive only: none of these attributes is a model feature. Sparse = fewer than 100 rows or 20 defaults.")
print(save(fig, "eda/05_default_by_group"))
record("eda.group_rates", {r.group: round(float(r.rate), 4) for r in G.itertuples()})
record("eda.headlines", {"pay_sep_ontime_rate_min": round(float(r_ok.min()), 4), "pay_sep_ontime_rate_max": round(float(r_ok.max()), 4),
                         "pay_sep_1_rate": round(float(g.loc[1, "rate"]), 4),
                         "util_sep_median": {"default": round(float(med[1]), 4), "no_default": round(float(med[0]), 4)},
                         "util_over_limit_share": round(float((u > 1).mean()), 4), "util_negative_share": round(float((u < 0).mean()), 4),
                         "limit_median": {"default": float(lm[1]), "no_default": float(lm[0])},
                         "bill_corr_min": round(float(off.min()), 4), "bill_corr_max": round(float(off.max()), 4)})
