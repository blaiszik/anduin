"""Score every design in solutions/ with the frozen scorer and print one table row each.

    python methods/kiefer-baselines/score_all.py

Read-only apart from stdout. Scores come from Model.evaluate() in gauge/model.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gauge.model import Model  # noqa: E402


def main():
    m = Model.load()
    rows = []
    for path in sorted((ROOT / "solutions").glob("*.json")):
        doc = json.loads(path.read_text())
        gauges = [(g["site"], g["grade"]) for g in doc["gauges"]]
        r = m.evaluate(gauges)
        rows.append((r["score"], path.name, doc.get("author"), r["feasible"], r.get("worst_regime", "-"), len(gauges), r.get("cost", 0), r["violations"]))
    rows.sort(key=lambda x: -x[0])
    print(f"{'score':>10}  {'file':<32} {'author':<12} {'feas':<5} {'worst':<7} {'n':>3} {'cost':>5}")
    for score, name, author, feas, worst, n, cost, viol in rows:
        print(f"{score:>10.6f}  {name:<32} {str(author):<12} {str(feas):<5} {worst:<7} {n:>3} {cost:>5g}")
        for v in viol:
            print(f"{'':>10}  violation: {v}")


if __name__ == "__main__":
    main()
