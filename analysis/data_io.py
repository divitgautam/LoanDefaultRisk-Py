"""Loading helpers. ID never enters memory (config.json "pii").

    d = credit()                 # data/clean/credit.csv, written only by _build/prepare.py
    ref = reference()            # data/clean/reference.json, written by _build/reconcile.py (R1)
"""
import json

import pandas as pd

from _setup import cfg, DATA

PII = set(cfg.get("pii", []))


def credit():
    """The clean table without personal columns."""
    return pd.read_csv(DATA / "credit.csv", usecols=lambda c: c not in PII)


def reference():
    """R1 reference numbers."""
    return json.loads((DATA / "reference.json").read_text(encoding="utf-8"))
