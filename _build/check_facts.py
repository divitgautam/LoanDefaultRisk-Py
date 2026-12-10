"""Every number in the published docs must come from results/metrics.json or data/clean/reference.json (docs/PLAN.md §8).

Run: .venv/Scripts/python -I _build/check_facts.py      exit 1 if any number has no source.
Two checks:
1. PINNED: the key claims, each tied to its metrics.json path and printed format, must appear verbatim.
2. Sweep: every other number must equal a source value v (or 100·v when the line uses % or pp) at its own precision.
   shortcut: the sweep is weak for 1-2 digit numbers (about 600 source values make chance matches likely); claims that
   matter go in PINNED. Structural constants (ratios, limits, years, sample-design figures) are listed in CONSTANTS.
Skipped: fenced code, inline code, image links, URLs, and digits that are part of a name (Q1, R1, 01_flags).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "docs" / "data_science_review.md", ROOT / "docs" / "analysis_gallery.md", ROOT / "README.md",
        ROOT / "docs" / "linkedin_post.md"]
CONSTANTS = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12,   # list items, ratios 2:1 5:1 10:1, bins, months, "8 shortlist counts"
    19, 26, 100, 20,                         # charts in the gallery, model features, sparse rule (rows, defaults)
    95, 2000, 1000, 600,                     # 95% intervals, bootstrap resamples, per 1,000, bin size
    0.5, 0.005, 0.05, 0.8, 0.145,            # chance level, Brier margin, alpha, power, chosen threshold
    350, 2005, 2009, 3.13,                   # UCI dataset id, cohort year, citation year, Python version
    24000,                                   # development rows (also audit.leakage.dev_rows)
    3000,                                    # LinkedIn's post length limit
}


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)


def sources():
    vals = set(CONSTANTS)
    for f in [ROOT / "results" / "metrics.json", ROOT / "data" / "clean" / "reference.json"]:
        vals |= set(leaves(json.loads(f.read_text(encoding="utf-8"))))
    return [float(v) for v in vals]


def numbers(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"https?://\S+", "", text)
    for m in re.finditer(r"(?<![\w.])[−-]?\d[\d,]*(?:\.\d+)?(?![\w])", text):
        tok = m.group(0)
        if re.search(r"\d:\d", text[m.start():m.end() + 2]) or text[m.end():m.end() + 1] == ":":
            continue                                                      # ratios like 5:1 (left side)
        unit = re.match(r"\s*(%|pp\b)", text[m.end():])
        yield tok, float(tok.replace("−", "-").replace(",", "")), bool(unit)


def matches(tok, x, vals, pct_line, has_unit=False):
    dec = len(tok.split(".")[1]) if "." in tok else 0
    for v in vals:
        forms = (100 * v,) if has_unit else ((v, 100 * v) if pct_line else (v,))
        for f in forms:
            if round(abs(f), dec) == round(abs(x), dec):
                return True
    return False


def get(M, path):
    for k in path.split("."):
        M = M[k] if not isinstance(M, list) else M[int(k)]
    return M


def pinned(M):
    """(doc, expected text): headline claims tied to their source path."""
    p = lambda path, fmt: fmt.format(get(M, path))
    R, G = "data_science_review.md", "analysis_gallery.md"
    return [
        (R, p("kickoff.roc_auc", "ROC-AUC {:.4f}")),
        (R, p("audit.leakage.max_single_auc", "ROC-AUC {:.3f}")),
        (R, p("test.metrics.xgb.roc_auc", "{:.3f} vs ") + p("test.metrics.lr.roc_auc", "{:.3f}")),
        (R, p("review.tests.Q1 test AUC, XGBoost − logistic.estimate", "+{:.4f}")),
        (R, p("review.tests.Q1 test cost at 5:1, XGBoost − logistic.p_holm", "Holm p = {:.3f}")),
        (R, "mean gap {:.1f} pp".format(100 * get(M, "test.metrics.lr.calib_gap"))),
        (R, "{} of 10 bins".format(get(M, "review.calibration_bins_outside"))),
        (R, "{:.1f} pp".format(100 * get(M, "review.calibration_worst_bin.gap"))),
        (R, "| 5:1 | {} | {:.0f} ".format(get(M, "review.cost_ratio.5.threshold"), get(M, "review.cost_ratio.5.flags_per_1000"))),
        (R, "{:.4f}".format(get(M, "test.cost"))),
        (R, "mean |SHAP| {:.2f}".format(get(M, "explain.mean_abs_shap.PAY_SEP"))),
        (R, "carry {:.0%}".format(get(M, "explain.share_repayment_status"))),
        (R, "+{:.2f} log-odds".format(get(M, "explain.dependence.pay_sep_mean_shap.2"))),
        (R, "{:.1f} pp more often than married".format(100 * get(M, "models.preseal.marital.fpr.gap"))),
        (R, "CI {:.2f} to {:.2f}".format(*[100 * x for x in get(M, "models.preseal.marital.fpr.ci")])),
        (R, "{} non-defaulting".format(get(M, "review.sample_sizes.others_nondefaulters_needed"))),
        (R, "{:,} scored".format(get(M, "review.sample_sizes.shadow_clients"))),
        (R, "{:,} flagged clients per arm".format(get(M, "review.sample_sizes.pilot_per_arm"))),
        (G, "{:,} rows".format(int(get(M, "audit.flags.rows.PAY_SEP 0 (undocumented)")))),
        (G, "833 rows sit in {} duplicate".format(get(M, "audit.flags.dup_groups"))),
        (G, "{:.0%} default".format(get(M, "eda.pay_sep_late2_rate"))),
        (G, "median NT$ {:,.0f} vs {:,.0f}".format(get(M, "eda.headlines.limit_median.default"), get(M, "eda.headlines.limit_median.no_default"))),
        (G, "r ≥ {:.2f}".format(get(M, "eda.headlines.bill_corr_min"))),
        (G, "men {:.1%} vs women {:.1%}".format(get(M, "eda.group_rates.sex: male"), get(M, "eda.group_rates.sex: female"))),
        (G, "costs {:.3f} per client".format(get(M, "models.oof.thresholds.lr_5.cost"))),
        (G, "AUC {:.2f})".format(get(M, "fairness.proxy_auc.marital"))),
        ("README.md", "{:.3f} vs {:.3f} (difference CI {:.4f} to {:.4f})".format(
            get(M, "test.cost"), get(M, "test.flag_all"), *get(M, "test.cost_minus_flag_all_ci")).replace("-", "−")),
        ("README.md", "ROC-AUC {:.3f} (CI {:.4f} to {:.4f})".format(get(M, "test.metrics.lr.roc_auc"), *get(M, "test.auc_ci_chosen"))),
        ("README.md", "{:.1f} pp (CI {:.2f} to {:.2f})".format(100 * get(M, "models.preseal.marital.fpr.gap"),
                                                             *[100 * x for x in get(M, "models.preseal.marital.fpr.ci")])),
        ("README.md", "about {:,} scored clients".format(get(M, "review.sample_sizes.shadow_clients"))),
    ]


def main():
    vals = sources()
    M = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    text = {d.name: d.read_text(encoding="utf-8") for d in DOCS if d.exists()}
    bad = [f"PINNED missing in {doc}: {exp!r}" for doc, exp in pinned(M) if doc in text and exp not in text[doc]]
    for doc in DOCS:
        if not doc.exists():
            continue
        for i, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            pct_line = "%" in line or " pp" in line
            for tok, x, unit in numbers(line):
                if not matches(tok, x, vals, pct_line, unit):
                    bad.append(f"{doc.name}:{i}: {tok}   | {line.strip()[:110]}")
    checked = [d.name for d in DOCS if d.exists()]
    if bad:
        print(f"check_facts FAIL: {len(bad)} numbers without a source in {checked}")
        print("\n".join(bad))
        sys.exit(1)
    print(f"check_facts PASS: {len(pinned(M))} pinned claims found; every other number in {checked} traces to metrics.json "
          "or reference.json")


if __name__ == "__main__":
    main()
