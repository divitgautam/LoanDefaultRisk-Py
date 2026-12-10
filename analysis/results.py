"""Results store: every published result number lives in results/metrics.json (docs/PLAN.md §3).

    record("kickoff.roc_auc", 0.77)      # dotted key -> nested JSON; merges with what is there
"""
import json
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "results" / "metrics.json"


def record(key, value):
    data = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    node = data
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return value
