"""Kiefer's baselines for the gauge network: all-C, greedy, best-of-random.

Run from the repo root, one process at a time:
    python -m methods.kiefer-baselines.baselines   (or: python methods/kiefer-baselines/baselines.py)
Writes solutions/kiefer-allC.json, solutions/kiefer-greedy.json, solutions/kiefer-random.json.
Every reported score comes from Model.evaluate() in the frozen gauge/model.py.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gauge.model import Model  # noqa: E402

SEED = 20261213
RANDOM_BUDGET_S = 60.0   # wall-clock safety stop
RANDOM_TRIES = 3_000_000   # fixed draw count, so the result reproduces exactly
GRADES = ["A", "B", "C"]


def feasible(m: Model, gauges):
    return not m.violations(gauges)


def value(m: Model, gauges):
    """Search objective: worst-regime explained share, ignoring relay (used only to rank)."""
    return min(m.explained(gauges).values())


def write(path: Path, author: str, method: str, gauges):
    doc = {
        "author": author,
        "method": method,
        "gauges": [{"site": int(s), "grade": g} for s, g in gauges],
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")


def all_c(m: Model):
    """Grade every gauge C. Add sites nearest the base first, keeping each addition feasible."""
    order = sorted(range(m.n), key=lambda s: (m.base_dist[s], s))
    gauges: list[tuple[int, str]] = []
    for s in order:
        if len(gauges) >= m.max_gauges:
            break
        trial = gauges + [(s, "C")]
        if feasible(m, trial):
            gauges = trial
    return gauges


def greedy(m: Model):
    """Marginal-gain greedy over (site, grade). A step may add a gauge only if the set stays
    fully feasible, so the relay chain is built as it grows (a site beyond 55 km of the base
    and of every gauge can never be added first). Result is feasible by construction."""
    gauges: list[tuple[int, str]] = []
    current = 0.0
    while len(gauges) < m.max_gauges:
        best, best_val = None, current
        used = {s for s, _ in gauges}
        for s in range(m.n):
            if s in used:
                continue
            for g in GRADES:
                trial = gauges + [(s, g)]
                if m.violations(trial):
                    continue
                v = value(m, trial)
                if v > best_val + 1e-12:
                    best, best_val = (s, g), v
        if best is None:
            break
        gauges.append(best)
        current = best_val
    return gauges


def random_feasible(m: Model, deadline: float, rng: random.Random):
    """Seeded rejection sampling: random size, random sites, random grades; keep the best
    feasible design seen before the deadline."""
    best, best_val, tries, accepted = None, -1.0, 0, 0
    while tries < RANDOM_TRIES and time.time() < deadline:
        tries += 1
        k = rng.randint(1, m.max_gauges)
        sites = rng.sample(range(m.n), k)
        gauges = [(s, rng.choice(GRADES)) for s in sites]
        if not feasible(m, gauges):
            continue
        accepted += 1
        v = min(m.evaluate(gauges)["per_regime"].values())
        if v > best_val:
            best, best_val = gauges, v
    return best, tries, accepted


def main():
    m = Model.load()
    out = ROOT / "solutions"
    results = {}

    t0 = time.time()
    g_c = all_c(m)
    results["allC"] = (g_c, time.time() - t0)
    write(out / "kiefer-allC.json", "kiefer", "all-C: add sites nearest the base, grade C, keep feasible", g_c)

    t0 = time.time()
    g_gr = greedy(m)
    results["greedy"] = (g_gr, time.time() - t0)
    write(out / "kiefer-greedy.json", "kiefer", "marginal-gain greedy over (site, grade), feasible at every step", g_gr)

    t0 = time.time()
    rng = random.Random(SEED)
    g_r, tries, accepted = random_feasible(m, time.time() + RANDOM_BUDGET_S, rng)
    results["random"] = (g_r, time.time() - t0)
    write(out / "kiefer-random.json", "kiefer", f"best of random feasible designs, seed {SEED}, {RANDOM_TRIES} draws", g_r)

    print(json.dumps({"seed": SEED, "random_tries": tries, "random_feasible": accepted}))
    for name, (g, secs) in results.items():
        if not g:
            print(json.dumps({"method": name, "score": None, "note": "no design found"}))
            continue
        r = m.evaluate(g)
        print(json.dumps({"method": name, "seconds": round(secs, 2), "n": len(g), **r}))


if __name__ == "__main__":
    main()
