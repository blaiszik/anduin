"""Simulated annealing over (site, grade) gauge sets, scored by the frozen Model.

Moves: add, drop, swap site, change grade. Infeasible proposals are rejected
(the chain only ever holds feasible designs). Objective: worst-regime share.
Usage: python anneal.py SEED SECONDS OUT_JSON [START_DESIGN_JSON]
"""
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gauge.model import Model  # noqa: E402

seed = int(sys.argv[1])
seconds = float(sys.argv[2])
out = sys.argv[3]
rng = random.Random(seed)
m = Model.load()
GR = sorted(m.grades)
N = m.n
T0, T1 = 0.02, 0.0002


def obj(d):
    if m.violations(d):
        return None
    return min(m.explained(d).values())


# feasible start: one gauge close to the mouth
start = [(0, "A")]
if len(sys.argv) > 4:
    start = [(g["site"], g["grade"]) for g in json.load(open(sys.argv[4]))["gauges"]]
cur = start
cur_v = obj(cur)
best, best_v = list(cur), cur_v
t_start = time.time()
it = 0
acc = 0
while True:
    el = time.time() - t_start
    if el > seconds:
        break
    frac = el / seconds
    T = T0 * (T1 / T0) ** frac
    r = rng.random()
    cand = list(cur)
    used = {s for s, _ in cand}
    if r < 0.25 and len(cand) < m.max_gauges:
        free = [s for s in range(N) if s not in used]
        cand.append((rng.choice(free), rng.choice(GR)))
    elif r < 0.45 and len(cand) > 1:
        cand.pop(rng.randrange(len(cand)))
    elif r < 0.75 and cand:
        i = rng.randrange(len(cand))
        free = [s for s in range(N) if s not in used]
        cand[i] = (rng.choice(free), cand[i][1])
    elif cand:
        i = rng.randrange(len(cand))
        cand[i] = (cand[i][0], rng.choice(GR))
    it += 1
    v = obj(cand)
    if v is None:
        continue
    if v >= cur_v or rng.random() < math.exp((v - cur_v) / T):
        cur, cur_v = cand, v
        acc += 1
        if cur_v > best_v:
            best, best_v = list(cur), cur_v

res = m.evaluate(best)
design = {
    "author": "metropolis",
    "method": f"simulated annealing (add/drop/swap/grade), seed {seed}, {seconds:g}s, {it} proposals" + (f", warm start {sys.argv[4]}" if len(sys.argv) > 4 else ""),
    "gauges": [{"site": int(s), "grade": g} for s, g in sorted(best)],
}
Path(out).write_text(json.dumps(design, indent=1) + "\n")
print(json.dumps({"seed": seed, "iters": it, "accepted": acc, "score": res["score"], "feasible": res["feasible"],
                  "per_regime": res["per_regime"], "n": len(best), "cost": res["cost"], "out": out}))
