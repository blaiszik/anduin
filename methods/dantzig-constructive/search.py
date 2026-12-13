"""Dantzig: constructive feasible build, then swap and grade-exchange local search.

Usage: python -m methods.dantzig-constructive.search  (run from repo root; one process, <=90 s)
Writes solutions/dantzig-constructive.json with the best design found.
Scores only come from gauge.model.Model.evaluate (frozen scorer).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gauge.model import Model  # noqa: E402

BUDGET_S = 80.0
M = Model.load()
N = M.n
GRADES = sorted(M.grades)
NAMES = M.regime_names


def feasible_add(gauges, site, grade):
    """Can (site, grade) be added while keeping every hard constraint? Relay is checked on the result."""
    sites = [s for s, _ in gauges]
    if site in sites or len(gauges) + 1 > M.max_gauges:
        return False
    if sum(M.grades[g]["cost"] + M.access[s] for s, g in gauges) + M.grades[grade]["cost"] + M.access[site] > M.budget + 1e-9:
        return False
    for s in sites:
        if M.same_reach[site, s] and M.site_dist[site, s] < M.min_gap_km - 1e-9:
            return False
    return True


def relay_ok(gauges):
    return not any("relay" in v for v in M.violations(gauges))


def marginal_pool(gauges):
    """Sites that keep relay satisfied if added: within relay_km of base or of an existing gauge."""
    sites = [s for s, _ in gauges]
    out = []
    for j in range(N):
        if j in sites:
            continue
        near_base = M.base_dist[j] <= M.relay_km + 1e-9
        near_gauge = any(M.site_dist[j, s] <= M.relay_km + 1e-9 for s in sites)
        if near_base or near_gauge:
            out.append(j)
    return out


def score_of(gauges):
    """Ignores feasibility, for search guidance only: min over regimes of explained share."""
    if not gauges:
        return -1.0
    per = M.explained(gauges)
    return min(per.values()) + 1e-3 * sum(per.values())


def greedy(rng=None, noise=0.0):
    """Add the (site, grade) with the best guided score until nothing fits."""
    gauges = []
    while True:
        best, best_v = None, -np.inf
        for j in marginal_pool(gauges):
            for g in GRADES:
                if not feasible_add(gauges, j, g):
                    continue
                trial = gauges + [(j, g)]
                if not relay_ok(trial):
                    continue
                v = score_of(trial)
                if rng is not None:
                    v *= 1.0 + noise * (rng.random() - 0.5)
                if v > best_v:
                    best, best_v = (j, g), v
        if best is None:
            break
        gauges.append(best)
    return gauges


def local_search(gauges, deadline):
    """First-improvement moves: change grade, swap site, drop, add. Keeps feasibility via Model.evaluate."""
    cur = list(gauges)
    cur_score = M.evaluate(cur)["score"]
    improved = True
    while improved and time.time() < deadline:
        improved = False
        # grade changes
        for i in range(len(cur)):
            for g in GRADES:
                if g == cur[i][1]:
                    continue
                trial = cur[:i] + [(cur[i][0], g)] + cur[i + 1 :]
                r = M.evaluate(trial)
                if r["feasible"] and r["score"] > cur_score + 1e-12:
                    cur, cur_score, improved = trial, r["score"], True
        # site swaps (keep grade), any unoccupied site
        for i in range(len(cur)):
            if time.time() > deadline:
                break
            occupied = {s for s, _ in cur}
            for j in range(N):
                if j in occupied:
                    continue
                trial = cur[:i] + [(j, cur[i][1])] + cur[i + 1 :]
                r = M.evaluate(trial)
                if r["feasible"] and r["score"] > cur_score + 1e-12:
                    cur, cur_score, improved = trial, r["score"], True
                    break
        # add one gauge if it fits
        if len(cur) < M.max_gauges:
            occupied = {s for s, _ in cur}
            for j in range(N):
                if j in occupied or time.time() > deadline:
                    continue
                for g in GRADES:
                    trial = cur + [(j, g)]
                    r = M.evaluate(trial)
                    if r["feasible"] and r["score"] > cur_score + 1e-12:
                        cur, cur_score, improved = trial, r["score"], True
                        break
        # drop one gauge (may free budget for later adds)
        for i in range(len(cur)):
            trial = cur[:i] + cur[i + 1 :]
            if not trial:
                continue
            r = M.evaluate(trial)
            if r["feasible"] and r["score"] > cur_score + 1e-12:
                cur, cur_score, improved = trial, r["score"], True
                break
    return cur, cur_score


def refill(gauges, rng):
    """Greedy refill of a partial design (guided score, feasibility kept)."""
    cur = list(gauges)
    while True:
        best, best_v = None, -np.inf
        for j in marginal_pool(cur):
            for g in GRADES:
                if not feasible_add(cur, j, g):
                    continue
                trial = cur + [(j, g)]
                if not relay_ok(trial):
                    continue
                v = score_of(trial) * (1.0 + 0.1 * (rng.random() - 0.5))
                if v > best_v:
                    best, best_v = (j, g), v
        if best is None:
            return cur
        cur.append(best)


def iterated_ls(start, deadline, seed):
    """Perturb (drop 2-3 random gauges, greedy refill, local search); accept if not worse."""
    rng = random.Random(seed)
    cur, cur_s = local_search(start, deadline)
    best, best_s = cur, cur_s
    it = 0
    while time.time() < deadline:
        it += 1
        k = rng.choice([2, 3])
        keep = list(cur)
        for _ in range(min(k, len(keep))):
            keep.pop(rng.randrange(len(keep)))
        cand = refill(keep, rng)
        cand, cs = local_search(cand, deadline)
        if cs >= cur_s - 1e-12 and M.evaluate(cand)["feasible"]:
            cur, cur_s = cand, cs
            if cs > best_s + 1e-12:
                best, best_s = cand, cs
    print(json.dumps({"ils_iters": it, "ils_best": best_s}), flush=True)
    return best, best_s


def main():
    t0 = time.time()
    deadline = t0 + BUDGET_S
    best, best_score, best_tag = None, -1.0, ""
    runs = [("greedy", None, 0.0)] + [(f"greedy-noise-seed{s}", random.Random(s), 0.15) for s in range(1, 3)]
    for tag, rng, noise in runs:
        if time.time() > t0 + BUDGET_S * (1 + 0.0) - 5:
            break
        per_run_deadline = time.time() + BUDGET_S / 3
        start = greedy(rng, noise)
        if not start:
            continue
        g0 = M.evaluate(start)["score"]
        found, s = iterated_ls(start, min(per_run_deadline, deadline), seed=len(tag) * 7 + 1)
        print(json.dumps({"start": tag, "greedy_score": g0, "after_ls": s, "n": len(found),
                          "t": round(time.time() - t0, 1)}), flush=True)
        if s > best_score and M.evaluate(found)["feasible"]:
            best, best_score, best_tag = found, s, tag
    design = {
        "author": "dantzig",
        "method": "constructive feasible greedy (guided score, relay/spacing/budget kept), then grade/swap/add/drop first-improvement local search; best of greedy + 2 seeded noisy restarts, each with iterated local search (drop 2-3 gauges, greedy refill, local search)",
        "gauges": [{"site": int(s), "grade": g} for s, g in best],
    }
    out = Path(__file__).resolve().parents[2] / "solutions" / "dantzig-constructive.json"
    out.write_text(json.dumps(design, indent=2) + "\n")
    res = M.evaluate(best)
    print(json.dumps({"best_start": best_tag, "result": res}, default=float))


if __name__ == "__main__":
    main()
