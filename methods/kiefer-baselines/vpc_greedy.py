"""Kiefer: value-per-cost greedy baseline for the gauge network.

    python methods/kiefer-baselines/vpc_greedy.py

Each step adds the feasible (site, grade) with the largest gain in worst-regime explained share
per unit of cost (grade cost + access cost). A step must keep the design fully feasible, so the
relay chain is built as it grows. Writes solutions/kiefer-vpc-greedy.json. Deterministic.
Scores come from Model.evaluate() in gauge/model.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gauge.model import Model  # noqa: E402

GRADES = ["A", "B", "C"]


def value(m: Model, gauges):
    return min(m.explained(gauges).values())


def vpc_greedy(m: Model):
    gauges: list[tuple[int, str]] = []
    current = 0.0
    while len(gauges) < m.max_gauges:
        used = {s for s, _ in gauges}
        best, best_ratio, best_val = None, 0.0, current
        for s in range(m.n):
            if s in used:
                continue
            for g in GRADES:
                trial = gauges + [(s, g)]
                if m.violations(trial):
                    continue
                v = value(m, trial)
                cost = m.grades[g]["cost"] + m.access[s]
                ratio = (v - current) / cost
                if ratio > best_ratio + 1e-15:
                    best, best_ratio, best_val = (s, g), ratio, v
        if best is None:
            break
        gauges.append(best)
        current = best_val
    return gauges


def main():
    m = Model.load()
    g = vpc_greedy(m)
    doc = {
        "author": "kiefer",
        "method": "value-per-cost greedy: max worst-regime gain per unit cost, feasible at every step",
        "gauges": [{"site": int(s), "grade": gr} for s, gr in g],
    }
    (ROOT / "solutions" / "kiefer-vpc-greedy.json").write_text(json.dumps(doc, indent=2) + "\n")
    r = m.evaluate(g)
    print(json.dumps({k: r[k] for k in ("feasible", "score", "worst_regime", "per_regime", "cost", "n_gauges", "violations")}))
    print("grades:", sorted(gr for _, gr in g))


if __name__ == "__main__":
    main()
