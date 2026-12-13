"""Dantzig round 2: iterated local search warm-started from Metropolis designs.

Builds on methods/dantzig-constructive/search.py (same moves: grade, swap, add, drop;
perturb by dropping 2-3 gauges, greedy refill). Starts from two Metropolis designs:
  - solutions/metropolis-sa-warm-dantzig.json (claimed 0.451138)
  - solutions/metropolis-sa-s3.json (cold-seed design with a different core)

Usage: python methods/dantzig-warm-ils/search.py  (run from repo root; one process, <=90 s)
Writes solutions/dantzig-warm-ils.json with the best feasible design found.
Scores only come from gauge.model.Model.evaluate (frozen scorer).
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gauge.model import Model  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "dantzig_constructive", ROOT / "methods" / "dantzig-constructive" / "search.py"
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

M = base.M
BUDGET_S = 80.0
PER_START_S = BUDGET_S / 2


def load_design(path):
    data = json.loads(Path(path).read_text())
    return [(int(g["site"]), g["grade"]) for g in data["gauges"]]


def main():
    t0 = time.time()
    deadline = t0 + BUDGET_S
    starts = [
        ("metropolis-warm-dantzig", ROOT / "solutions" / "metropolis-sa-warm-dantzig.json"),
        ("metropolis-s3", ROOT / "solutions" / "metropolis-sa-s3.json"),
    ]
    best, best_score, best_tag = None, -1.0, ""
    for tag, path in starts:
        if time.time() > deadline - 5:
            break
        start = load_design(path)
        r0 = M.evaluate(start)
        per_deadline = min(time.time() + PER_START_S, deadline)
        found, s = base.iterated_ls(start, per_deadline, seed=len(tag) * 11 + 3)
        rf = M.evaluate(found)
        print(json.dumps({"start": tag, "start_score": r0["score"], "start_feasible": r0["feasible"],
                          "after_ils": s, "found_feasible": rf["feasible"], "n": len(found),
                          "t": round(time.time() - t0, 1)}), flush=True)
        if rf["feasible"] and s > best_score:
            best, best_score, best_tag = found, s, tag
    if best is None:
        print(json.dumps({"error": "no feasible design found"}))
        return
    design = {
        "author": "dantzig",
        "method": (f"iterated local search (grade, swap, add, drop; perturb drop 2-3 + greedy refill), "
                   f"warm start from {best_tag}; single process, 80 s total"),
        "gauges": [{"site": int(s), "grade": g} for s, g in best],
    }
    out = ROOT / "solutions" / "dantzig-warm-ils.json"
    out.write_text(json.dumps(design, indent=2) + "\n")
    res = M.evaluate(best)
    print(json.dumps({"best_start": best_tag, "result": res}, default=float))


if __name__ == "__main__":
    main()
