"""Kiefer: exhaustive 1-swap and 2-swap neighbourhood of a design, scored by the frozen scorer.

    python methods/kiefer-neighbourhood/neighbourhood.py solutions/metropolis-sa-warm-dantzig.json

Moves enumerated, all around the given design D (|D| = k):
  grade    : change one gauge's grade, site kept               (1-swap, same site)
  swap1    : move one gauge to any free site, any grade          (1-swap)
  drop1    : remove one gauge                                    (count falls to k-1)
  drop2    : remove two gauges                                   (count falls to k-2)
  swap2    : remove two gauges and add two (distinct free sites, any grades)
  drop2add1: remove two gauges and add one (count k-1)
Every candidate is checked with Model.violations (feasibility) and, if feasible, scored with
Model.evaluate. Only the frozen gauge/model.py is used for scores. Single process, no randomness.
Writes a summary to stdout and, if any strictly better feasible design is found, to solutions/.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gauge.model import Model  # noqa: E402

GRADES = ["A", "B", "C"]
EPS = 1e-9


def load_design(path: Path):
    doc = json.loads(path.read_text())
    return [(int(g["site"]), g["grade"]) for g in doc["gauges"]], doc


def main():
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "solutions" / "metropolis-sa-warm-dantzig.json").resolve()
    m = Model.load()
    base, _ = load_design(path)
    base_res = m.evaluate(base)
    base_score = base_res["score"]
    assert base_res["feasible"], base_res["violations"]
    t0 = time.time()

    pool_all = [(s, g) for s in range(m.n) for g in GRADES]
    cost_of = lambda sg: m.grades[sg[1]]["cost"] + m.access[sg[0]]  # noqa: E731

    stats = Counter()
    best = {}          # move type -> (score, design)
    improvers = []     # strictly better feasible designs
    feasible_scores = {}  # move type -> list of scores (for distribution)

    def consider(kind, design):
        stats[f"{kind}:tried"] += 1
        if not design:
            return
        viol = m.violations(design)
        if viol:
            return
        stats[f"{kind}:feasible"] += 1
        score = m.evaluate(design)["score"]
        feasible_scores.setdefault(kind, []).append(score)
        if kind not in best or score > best[kind][0]:
            best[kind] = (score, list(design))
        if score > base_score + EPS:
            improvers.append((score, kind, list(design)))

    budget = m.budget
    base_cost = sum(cost_of(g) for g in base)
    n = len(base)
    base_sites = {s for s, _ in base}

    # grade and 1-swap: remove gauge i, add any (site, grade) on a site free after removal
    for i in range(n):
        rest = base[:i] + base[i + 1:]
        rest_sites = {s for s, _ in rest}
        rest_cost = sum(cost_of(g) for g in rest)
        for sg in pool_all:
            if sg[0] in rest_sites:
                continue
            if rest_cost + cost_of(sg) > budget + EPS:
                stats["swap1:budget_pruned"] += 1
                continue
            kind = "grade" if sg[0] == base[i][0] else "swap1"
            consider(kind, rest + [sg])

    # drop1
    for i in range(n):
        consider("drop1", base[:i] + base[i + 1:])

    # two-gauge removals: drop2, swap2, drop2add1
    for i, j in itertools.combinations(range(n), 2):
        rest = [g for k, g in enumerate(base) if k not in (i, j)]
        consider("drop2", rest)
        rest_sites = {s for s, _ in rest}
        rest_cost = sum(cost_of(g) for g in rest)
        free = [sg for sg in pool_all if sg[0] not in rest_sites]
        for a in free:  # add one: drop2add1
            if rest_cost + cost_of(a) <= budget + EPS:
                consider("drop2add1", rest + [a])
        ca = [(a, cost_of(a)) for a in free]
        for x in range(len(ca)):
            a, ca_cost = ca[x]
            room = budget - rest_cost - ca_cost
            for y in range(x + 1, len(ca)):
                b, cb_cost = ca[y]
                if a[0] == b[0]:
                    continue
                if cb_cost > room + EPS:
                    stats["swap2:budget_pruned"] += 1
                    continue
                consider("swap2", rest + [a, b])

    elapsed = time.time() - t0
    summary = {
        "design": str(path.relative_to(ROOT)),
        "base_score": base_score,
        "base_worst_regime": base_res["worst_regime"],
        "base_cost": base_cost,
        "seconds": round(elapsed, 1),
        "counts": dict(sorted(stats.items())),
        "by_kind": {},
        "strictly_better_feasible": len(improvers),
    }
    for kind in ["grade", "swap1", "drop1", "drop2", "drop2add1", "swap2"]:
        if kind not in best:
            summary["by_kind"][kind] = {"feasible": 0}
            continue
        sc = sorted(feasible_scores[kind], reverse=True)
        n_ties = sum(1 for s in sc if abs(s - base_score) <= EPS)
        summary["by_kind"][kind] = {
            "feasible": len(sc),
            "best": round(best[kind][0], 6),
            "best_design": [[s, g] for s, g in sorted(best[kind][1])],
            "equal_to_base": n_ties,
            "top5": [round(x, 6) for x in sc[:5]],
        }
    print(json.dumps(summary, indent=2))

    if improvers:
        improvers.sort(key=lambda x: -x[0])
        score, kind, design = improvers[0]
        out = ROOT / "solutions" / f"kiefer-nbr-{kind}-{score:.6f}.json"
        out.write_text(json.dumps({
            "author": "kiefer",
            "method": f"{kind} neighbour of {path.name}, best of exhaustive enumeration",
            "gauges": [{"site": int(s), "grade": g} for s, g in design],
        }, indent=2) + "\n")
        print(f"WROTE {out}")


if __name__ == "__main__":
    main()
