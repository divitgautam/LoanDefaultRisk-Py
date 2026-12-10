"""Phase 5 training (docs/PLAN.md §5). Run: .venv/Scripts/python -I _build/train.py   (about 20-40 minutes)

Development rows only. For each of 5 outer grouped folds: tune inside the training part (3 grouped inner folds, log loss),
refit, score the held-out fold -> out-of-fold (OOF) raw scores for both models. Then one search on all development rows
gives the final hyperparameters and one base model per family refit on all development rows.
Writes models/oof.csv, models/final_logistic.joblib, models/final_xgboost.joblib, models/train_log.json (all git-ignored).
XGBoost: each inner validation fold is also its early-stopping set (50 rounds, cap 2,000 trees); n_estimators for the
refit = mean best iteration over the 3 inner folds.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.model_selection import GridSearchCV, ParameterSampler, StratifiedGroupKFold  # noqa: E402

from features import FEATURES, logistic_pipeline  # noqa: E402

SEED = 42
CS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
SPACE = {"max_depth": randint(2, 7), "learning_rate": loguniform(0.02, 0.2), "min_child_weight": randint(1, 21),
         "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4)}
CONFIGS = list(ParameterSampler(SPACE, n_iter=20, random_state=SEED))
OUT = ROOT / "models"
QUICK = "--quick" in sys.argv                     # timing run: 2 configs, 1 outer fold


def sgkf(n):
    return StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)


def tune_logistic(X, y, g):
    gs = GridSearchCV(logistic_pipeline(), {"lr__alpha": [1 / c for c in CS]}, scoring="neg_log_loss", cv=sgkf(3), n_jobs=-1)
    gs.fit(X, y, groups=g)
    return 1 / gs.best_params_["lr__alpha"], -gs.best_score_


def xgb_model(cfg, n_estimators, early=True):
    return xgb.XGBClassifier(**cfg, n_estimators=n_estimators, tree_method="hist", eval_metric="logloss",
                             early_stopping_rounds=50 if early else None, random_state=SEED, n_jobs=-1)


def tune_xgboost(X, y, g, configs):
    best = None
    for cfg in configs:
        losses, iters = [], []
        for tr, va in sgkf(3).split(X, y, g):
            m = xgb_model(cfg, 2000).fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
            losses.append(log_loss(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
            iters.append(m.best_iteration + 1)
        score = float(np.mean(losses))
        if best is None or score < best[2]:
            best = (cfg, int(round(np.mean(iters))), score)
    return best


def main():
    t0 = time.time()
    d = pd.read_csv(ROOT / "data" / "clean" / "credit.csv")
    dev = d[d["split"] == "dev"].reset_index(drop=True)
    del d                                                    # test rows are not used here
    X, y, g = dev[FEATURES], dev["default"], dev["dup_group"]
    configs = CONFIGS[:2] if QUICK else CONFIGS
    oof = pd.DataFrame({"row": dev.index, "default": y, "dup_group": g, "fold": -1, "lr": np.nan, "xgb": np.nan})
    log = {"outer": []}
    for k, (tr, va) in enumerate(sgkf(5).split(X, y, g)):
        C, lr_ll = tune_logistic(X.iloc[tr], y.iloc[tr], g.iloc[tr])
        lr = logistic_pipeline(C).fit(X.iloc[tr], y.iloc[tr])
        cfg, n_est, x_ll = tune_xgboost(X.iloc[tr], y.iloc[tr], g.iloc[tr], configs)
        xm = xgb_model(cfg, n_est, early=False).fit(X.iloc[tr], y.iloc[tr])
        oof.loc[va, "fold"] = k
        oof.loc[va, "lr"] = lr.predict_proba(X.iloc[va])[:, 1]
        oof.loc[va, "xgb"] = xm.predict_proba(X.iloc[va])[:, 1]
        log["outer"].append({"fold": k, "C": C, "lr_inner_logloss": lr_ll, "xgb": cfg | {"n_estimators": n_est},
                             "xgb_inner_logloss": x_ll, "minutes": round((time.time() - t0) / 60, 1)})
        print(f"fold {k}: C={C}, xgb n={n_est} depth={cfg['max_depth']}  ({log['outer'][-1]['minutes']} min)", flush=True)
        if QUICK:
            print("quick run done"); return
    assert oof["fold"].min() >= 0 and oof[["lr", "xgb"]].notna().all().all()
    C, _ = tune_logistic(X, y, g)
    cfg, n_est, _ = tune_xgboost(X, y, g, configs)
    OUT.mkdir(exist_ok=True)
    joblib.dump(logistic_pipeline(C).fit(X, y), OUT / "final_logistic.joblib")
    joblib.dump(xgb_model(cfg, n_est, early=False).fit(X, y), OUT / "final_xgboost.joblib")
    log["final"] = {"C": C, "xgb": cfg | {"n_estimators": n_est}, "minutes": round((time.time() - t0) / 60, 1)}
    oof.to_csv(OUT / "oof.csv", index=False)
    (OUT / "train_log.json").write_text(json.dumps(log, indent=2, default=float) + "\n", encoding="utf-8")
    print("final:", log["final"], flush=True)


if __name__ == "__main__":
    main()
