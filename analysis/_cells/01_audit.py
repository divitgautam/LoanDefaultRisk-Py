# %% [markdown]
# # 01 · Audit (Phase 2)
# Hard asserts, data-quality flags with a decision each, and the leakage review (docs/PLAN.md §2). Writes `docs/audit.md` and
# `docs/audit/*.png`. The leakage screen uses development rows only; the test rows are dropped on load.
# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from IPython.display import display
from sklearn.metrics import roc_auc_score
from _setup import *
from data_io import *
from features import FEATURES, MONTHS, PAY, BILL, PAYAMT
from results import record
d = credit()
ids = pd.read_csv(DATA / "credit.csv", usecols=["ID"])["ID"]          # read only for the uniqueness assert
# %% [markdown]
# ## 1. Must hold (asserted)
# %%
assert len(d) == 30_000 and ids.is_unique
assert set(d["default"]) == {0, 1} and d.notna().all().all()
assert (d["LIMIT_BAL"] > 0).all() and d["AGE"].between(21, 79).all()
print("asserts pass: 30,000 rows, ID unique, default in {0, 1}, no missing values, LIMIT_BAL > 0, AGE", d.AGE.min(), "to", d.AGE.max())
# %% [markdown]
# ## 2. Flags, each with a decision
# Codes outside the UCI documentation, negative bills, payments above the previous month's bill, duplicate profiles.
# %%
edu = d["EDUCATION"].value_counts().sort_index()
mar = d["MARRIAGE"].value_counts().sort_index()
pay_codes = pd.DataFrame({c: d[c].value_counts() for c in PAY}).fillna(0).astype(int).sort_index()
neg_bill_rows = int((d[BILL] < 0).any(axis=1).sum())
over = {f"PAYAMT_{a} > BILL_{b}": int(((d[f"PAYAMT_{a}"] > d[f"BILL_{b}"]) & (d[f"BILL_{b}"] > 0)).sum())
        for a, b in zip(MONTHS[:-1], MONTHS[1:])}
over_rows = int(pd.concat([(d[f"PAYAMT_{a}"] > d[f"BILL_{b}"]) & (d[f"BILL_{b}"] > 0)
                           for a, b in zip(MONTHS[:-1], MONTHS[1:])], axis=1).any(axis=1).sum())
dup = d["dup_group"].duplicated(keep=False)
grp = d[dup].groupby("dup_group")["default"].agg(["size", "nunique"])
conflict_groups, conflict_rows = int((grp["nunique"] > 1).sum()), int(grp.loc[grp["nunique"] > 1, "size"].sum())
zero_profile = int((d[BILL + PAYAMT] == 0).all(axis=1).sum())
zero_dup = int(((d[BILL + PAYAMT] == 0).all(axis=1) & dup).sum())
code1_later = int(pay_codes.loc[1, PAY[1:]].max())
FLAGS = pd.DataFrame([
    ("EDUCATION 0, 5 or 6 (undocumented)", int(edu.reindex([0, 5, 6], fill_value=0).sum()), "kept as their own categories"),
    ("MARRIAGE 0 (undocumented)", int(mar.get(0, 0)), "kept as its own group (fairness: 'unknown')"),
    ("PAY_SEP −2 (undocumented)", int(pay_codes.loc[-2, "PAY_SEP"]), "kept as its own category"),
    ("PAY_SEP 0 (undocumented)", int(pay_codes.loc[0, "PAY_SEP"]), "kept as its own category"),
    ("PAY code 1 used almost only in September", int(pay_codes.loc[1, "PAY_SEP"]),
     f"kept; codes are not comparable across months (later months ≤ {code1_later}), so each month is one-hot encoded and never summed"),
    ("Rows with a negative bill (any month)", neg_bill_rows, "kept; signed log transform"),
    ("Rows paying above the previous month's positive bill", over_rows, "kept; reported as overpayment"),
    ("Rows in duplicate profiles", int(dup.sum()), f"grouped in every split ({d.loc[dup, 'dup_group'].nunique()} groups)"),
    ("Rows in duplicate profiles with conflicting labels", conflict_rows, f"kept; label noise ({conflict_groups} groups)"),
], columns=["flag", "rows", "decision"])
display(FLAGS)
print("zero bills and payments in all six months:", zero_profile, "rows")
record("audit.flags", {"rows": {r.flag: r.rows for r in FLAGS.itertuples()}, "pay1_later_max": code1_later,
                       "dup_groups": int(d.loc[dup, "dup_group"].nunique()), "conflict_groups": int(conflict_groups),
                       "zero_profile_rows": int(zero_profile), "zero_profile_dup_rows": zero_dup})
display(pay_codes)
# %%
assert int(edu.reindex([0, 5, 6]).fillna(0).sum()) == 14 + 280 + 51 and int(mar.get(0, 0)) == 54            # shortlist counts
assert int(pay_codes.loc[-2, "PAY_SEP"]) == 2_759 and int(pay_codes.loc[0, "PAY_SEP"]) == 14_737
assert zero_dup > dup.sum() / 2 and code1_later < 50          # the two claims written into audit.md
fig, ax = new_fig(h=3.9, left=0.42)
bar_h(ax, FLAGS["flag"], FLAGS["rows"], fmt=lambda v: f"{v:,.0f}")
headline(fig, f"Every flag is kept and handled, none is dropped: the largest is PAY_SEP 0 on {pay_codes.loc[0, 'PAY_SEP']:,} rows",
         "Rows affected by each data-quality flag, 30,000 clients")
footnote(fig, "Source: UCI 350 (Yeh 2009, CC BY 4.0). Undocumented codes stay separate categories; duplicates are grouped so no profile spans the split.")
print(save(fig, "audit/01_flags"))
# %% [markdown]
# ## 3. Leakage review
# Timing: each column with the month it describes. Pass if every feature describes September 2005 or earlier.
# Single-feature ROC-AUC on development rows, direction-adjusted (max(AUC, 1 − AUC)); above 0.85 is a leakage flag.
# %%
month_of = {**{c: "static (at observation)" for c in ["LIMIT_BAL", "EDUCATION"]},
            **{f"{p}_{m}": f"{m.title()} 2005" for p in ["PAY", "BILL", "PAYAMT", "UTIL"] for m in MONTHS}}
dev = d[d["split"] == "dev"]
auc = {c: roc_auc_score(dev["default"], dev[c]) for c in FEATURES}
LEAK = pd.DataFrame({"describes": [month_of[c] for c in FEATURES],
                     "auc_adjusted": [max(auc[c], 1 - auc[c]) for c in FEATURES]}, index=FEATURES)
LEAK["flag"] = LEAK["auc_adjusted"] > 0.85
timing_pass = all(v.startswith("static") or v.split()[0] in [m.title() for m in MONTHS] for v in LEAK["describes"])
assert timing_pass and not LEAK["flag"].any(), LEAK[LEAK["flag"]]
display(LEAK.sort_values("auc_adjusted", ascending=False).head(8))
top = LEAK["auc_adjusted"].idxmax()
record("audit.leakage", {"max_single_auc": round(float(LEAK.loc[top, "auc_adjusted"]), 4), "max_feature": top,
                         "open_flags": int(LEAK["flag"].sum()), "timing_pass": bool(timing_pass), "dev_rows": int(len(dev))})
# %%
L = LEAK.sort_values("auc_adjusted", ascending=False).head(12)
fig, ax = new_fig(h=4.2, left=0.2)
bar_h(ax, L.index, L["auc_adjusted"], fmt=lambda v: f"{v:.3f}", highlight=[0], zero=False)
ax.axvline(0.85, color=ALERT, lw=1.2, ls="--"); ax.set_xlim(0.5, 0.9)
note(ax, 0.848, len(L) - 0.6, "leakage flag above 0.85", ha="right", fontsize=8.5, color=ALERT)
headline(fig, f"No single feature leaks: the strongest, {top}, reaches ROC-AUC {LEAK.loc[top, 'auc_adjusted']:.3f} (flag: 0.85)",
         f"Single-feature ROC-AUC (direction-adjusted), development rows (n = {len(dev):,}), top 12 of {len(FEATURES)}; bars start at 0.5 (no skill)")
footnote(fig, "Every feature describes September 2005 or earlier; the outcome is October 2005 (inferred from the next-month label). Test rows not used.")
print(save(fig, "audit/02_leakage_auc"))
# %% [markdown]
# ## 4. docs/audit.md
# %%
lines = ["# Data audit (Phase 2)", "",
         "Generated by `analysis/_cells/01_audit.py`; do not edit by hand. Source: UCI 350 (Yeh 2009, CC BY 4.0).", "",
         "## Must hold (asserted)",
         f"30,000 rows; ID unique; `default` in {{0, 1}}; no missing values; LIMIT_BAL > 0; AGE {d.AGE.min()}–{d.AGE.max()} (within 21–79).", "",
         "## Flags and decisions", "", "| Flag | Rows | Decision |", "|---|---:|---|",
         *[f"| {r.flag} | {r.rows:,} | {r.decision} |" for r in FLAGS.itertuples()], "",
         f"Rows with zero bills and payments in all six months: {zero_profile:,} (kept); {zero_dup:,} of the {int(dup.sum()):,} duplicate-profile rows are of this kind.", "",
         "PAY status codes by month (rows):", "", "| code | " + " | ".join(PAY) + " |", "|---:|" + "---:|" * len(PAY),
         *[f"| {i} | " + " | ".join(f"{v:,}" for v in r) + " |" for i, r in pay_codes.iterrows()], "",
         "## Leakage review", "",
         f"Timing check: {'pass' if timing_pass else 'FAIL'} (every feature describes September 2005 or earlier).",
         f"Single-feature ROC-AUC on {len(dev):,} development rows: highest {top} = {LEAK.loc[top, 'auc_adjusted']:.3f}; "
         f"open leakage flags (> 0.85): {int(LEAK['flag'].sum())}.", "",
         "| Feature | Describes | ROC-AUC (adjusted) |", "|---|---|---:|",
         *[f"| {c} | {r.describes} | {r.auc_adjusted:.3f} |" for c, r in LEAK.iterrows()], "",
         "Charts: `docs/audit/01_flags.png`, `docs/audit/02_leakage_auc.png`."]
(DOCS / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", DOCS / "audit.md")
