"""Draws docs/approach.png (1920x1080) and docs/key_insights.png (1080x1350) for the README and the LinkedIn post.
Every number is read from results/metrics.json. Run: .venv/Scripts/python -I _build/make_publish_images.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
M = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
NAVY, BRAND, ACCENT, WHITE, INK, MUTED, SOFT = "#13263F", "#1F5FA8", "#F2A900", "#FFFFFF", "#1B2430", "#55606E", "#C8D6E8"
plt.rcParams["font.family"] = "Segoe UI"
T, OOF, R = M["test"], M["models"], M["review"]
gap = M["models"]["preseal"]["marital"]["fpr"]


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), w, h, fc=NAVY, ec="none", zorder=0))
    return fig, ax


# ------------------------------------------------------------------ approach diagram
W, H = 19.2, 10.8
fig, ax = canvas(W, H)
ax.text(.8, 9.95, "From card history to a withheld recommendation", color=WHITE, fontsize=34, weight="bold", va="top")
ax.text(.8, 9.1, "How LoanDefaultRisk-Py was built: reconcile first, tune without touching the test set, gate on fairness, read the test once",
        color=SOFT, fontsize=15, va="top")
stages = [
    ("01", "DATA", "UCI 350, CC BY 4.0", ["30,000 card clients, 2005", "6 months of history each", "Download hash-checked", "Raw rows stay local", "Only aggregates published"]),
    ("02", "AUDIT", "Reconcile and flag", ["Two count paths agree", "Undocumented codes kept", "833 duplicate rows grouped", "No leaking feature", f"Kickoff AUC {M['kickoff']['roc_auc']:.3f}"]),
    ("03", "MODELS", "Nested, grouped CV", ["Logistic vs XGBoost", "Sigmoid calibration", "Cost = 5 x missed + false", f"Threshold {OOF['oof']['threshold']} at 5:1", "Logistic kept by rule"]),
    ("04", "GATES", "Before the test set", ["Calibration gap under 3 pp", "TPR/FPR gaps under 10 pp", "Fails: marital FPR", f"gap {gap['gap'] * 100:.1f} pp out of fold", "Test read once anyway"]),
    ("05", "REVIEW", "Answers with intervals", ["5 questions, Holm-corrected", "Cluster bootstrap CIs", "SHAP, fairness, proxies", "Tests sized, not actions", "Every number fact-checked"]),
]
n = len(stages); g = .42; left = .8; cw = (W - 2 * left - (n - 1) * g) / n; top, ch = 8.1, 5.15
for i, (num, name, tag, lines) in enumerate(stages):
    x = left + i * (cw + g)
    ax.add_patch(FancyBboxPatch((x, top - ch), cw, ch, boxstyle="round,pad=0,rounding_size=.22", fc=WHITE, ec="none", zorder=2))
    ax.add_patch(FancyBboxPatch((x, top - .14), cw, .14, boxstyle="round,pad=0,rounding_size=.07", fc=ACCENT if i % 2 else BRAND, ec="none", zorder=3))
    ax.text(x + .32, top - .45, num, color=BRAND, fontsize=30, weight="bold", va="top", zorder=4)
    ax.text(x + .32, top - 1.32, name, color=INK, fontsize=17, weight="bold", va="top", zorder=4)
    ax.text(x + .32, top - 1.82, tag, color=MUTED, fontsize=12.5, va="top", style="italic", zorder=4)
    for j, ln in enumerate(lines):
        ax.text(x + .32, top - 2.45 - j * .5, ln, color=INK, fontsize=12.2, va="top", zorder=4)
    if i < n - 1:
        ax.add_patch(FancyArrowPatch((x + cw + .04, top - ch / 2), (x + cw + g - .04, top - ch / 2),
                                     arrowstyle="-|>,head_length=8,head_width=6", color=ACCENT, lw=2.5, zorder=5))
ax.add_patch(FancyBboxPatch((left, 1.45), W - 2 * left, 1.05, boxstyle="round,pad=0,rounding_size=.18", fc=BRAND, ec="none", zorder=2))
ax.text(W / 2, 2.18, "Outcome: withheld. The model beats both simple rules, but fails the pre-set fairness gate", color=WHITE,
        fontsize=15, weight="bold", ha="center", va="center", zorder=3)
ax.text(W / 2, 1.76, f"Test cost {T['cost']:.3f} per client vs {T['flag_all']:.3f} flag everyone and {T['flag_none']:.3f} flag no one  |  "
        f"ROC-AUC {T['metrics']['lr']['roc_auc']:.3f}  |  offline demonstration, not a lending decision", color="#E3ECF6", fontsize=12.5,
        ha="center", va="center", zorder=3)
ax.text(.8, .6, "Data: Yeh (2009), UCI Machine Learning Repository, CC BY 4.0  ·  Python: pandas, scikit-learn, XGBoost, SHAP, fairlearn",
        color=SOFT, fontsize=11.5, va="center")
fig.savefig(OUT / "approach.png", dpi=100); plt.close(fig)

# ------------------------------------------------------------------ key insights card
W, H = 10.8, 13.5
fig, ax = canvas(W, H)
ax.text(.7, 12.85, "Good enough to beat the baselines.", color=WHITE, fontsize=27, weight="bold", va="top")
ax.text(.7, 12.2, "Not fair enough to recommend.", color=ACCENT, fontsize=27, weight="bold", va="top")
ax.text(.7, 11.45, "Credit card default model, 30,000 clients, sealed 6,000-client test set", color=SOFT, fontsize=13.5, va="top")
cr = R["cost_ratio"]
cards = [
    (f"{T['cost']:.3f}", f"review cost per client on test vs {T['flag_all']:.3f} for flagging everyone",
     f"cost = 5 per missed default + 1 per false flag; ROC-AUC {T['metrics']['lr']['roc_auc']:.3f} "
     f"(95% CI {T['auc_ci_chosen'][0]:.3f} to {T['auc_ci_chosen'][1]:.3f})"),
    (f"{gap['gap'] * 100:.1f} pp", "more false flags for marital status 'others' than married",
     f"out of fold, 95% CI {gap['ci'][0] * 100:.1f} to {gap['ci'][1] * 100:.1f} pp; above the 10 pp limit, so withheld"),
    (f"{M['eda']['pay_sep_late2_rate']:.0%}", "default rate when two or more months late in September",
     f"vs {M['eda']['headlines']['pay_sep_ontime_rate_min']:.0%} to {M['eda']['headlines']['pay_sep_ontime_rate_max']:.0%} "
     f"for on-time codes; repayment status carries {M['explain']['share_repayment_status']:.0%} of the model's attribution"),
    (f"{cr['2']['missed_per_1000']:.0f} → {cr['10']['missed_per_1000']:.0f}", "missed defaults per 1,000 from a 2:1 to a 10:1 cost ratio",
     f"while flags rise from {cr['2']['flags_per_1000']:.0f} to {cr['10']['flags_per_1000']:.0f} per 1,000: the ratio sets the workload"),
]
y = 10.85
for big, head, sub in cards:
    ax.add_patch(FancyBboxPatch((.7, y - 2.15), W - 1.4, 2.0, boxstyle="round,pad=0,rounding_size=.2", fc=WHITE, ec="none", zorder=2))
    ax.add_patch(FancyBboxPatch((.7, y - 2.15), .14, 2.0, boxstyle="round,pad=0,rounding_size=.07", fc=ACCENT, ec="none", zorder=3))
    ax.text(1.15, y - .35, big, color=BRAND, fontsize=30, weight="bold", va="top", zorder=4)
    ax.text(1.15, y - 1.15, head, color=INK, fontsize=13.5, weight="bold", va="top", zorder=4)
    ax.text(1.15, y - 1.6, sub, color=MUTED, fontsize=10.8, va="top", zorder=4, wrap=True)
    y -= 2.35
ax.text(.7, .95, "Offline demonstration on 2005 data; no lending decision is modelled. SHAP describes the model, not causes.",
        color=SOFT, fontsize=10.5, va="center")
ax.text(.7, .55, "Data: Yeh (2009), UCI Machine Learning Repository, CC BY 4.0", color=SOFT, fontsize=10.5, va="center")
fig.savefig(OUT / "key_insights.png", dpi=100); plt.close(fig)
print("wrote docs/approach.png, docs/key_insights.png")
