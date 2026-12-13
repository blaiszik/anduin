"""Core-fixed simulated annealing over the Anduin gauge network.

The nine shared core sites (2, 5, 12, 21, 26, 32, 45, 50, 87) stay gauged in every
chain; only their grades may change. The free gauges (other sites) are annealed with
add / drop / swap-site / change-grade moves. Infeasible proposals are rejected, so the
chain only holds feasible designs.

Objective modes:
  min  : worst-regime share (the scorer's objective)
  lex  : worst regime plus 0.1 * second-lowest regime, so a plateau where low and
         normal move together is not flat. The reported score is always the true min.

Usage: python anneal_core.py SEED SECONDS OUT_JSON MODE START_DESIGN_JSON
"""
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gauge.model import Model  # noqa: E402

CORE = [2, 5, 12, 21, 26, 32, 45, 50, 87]
seed = int(sys.argv[1])
seconds = float(sys.argv[2])
out = sys.argv[3]
mode = sys.argv[4]
start_path = sys.argv[5]
assert mode in ("min", "lex")

rng = random.Random(seed)
m = Model.load()
GR = sorted(m.grades)
N = m.n
T0, T1 = 0.01, 0.0001
FREE_SITES = [s for s in range(N) if s not in CORE]


def val(d):
    """Return (scalar for acceptance, true min) or None if infeasible."""
    if m.violations(d):
        return None
    per = sorted(m.explained(d).values())
    mn = per[0]
    if mode == "min":
        return mn, mn
    return mn + 0.1 * per[1], mn


start = [(g["site"], g["grade"]) for g in json.load(open(start_path))["gauges"]]
cur = start
cur_v = val(cur)
assert cur_v is not None, "start design is infeasible"
best, best_true = list(cur), cur_v[1]
t_start = time.time()
it = 0
acc = 0
while True:
    el = time.time() - t_start
    if el > seconds:
        break
    T = T0 * (T1 / T0) ** (el / seconds)
    cand = list(cur)
    used = {s for s, _ in cand}
    free_idx = [i for i, (s, _) in enumerate(cand) if s not in CORE]
    core_idx = [i for i, (s, _) in enumerate(cand) if s in CORE]
    r = rng.random()
    if r < 0.2 and len(free_idx) < m.max_gauges - len(CORE):
        avail = [s for s in FREE_SITES if s not in used]
        if avail:
            cand.append((rng.choice(avail), rng.choice(GR)))
    elif r < 0.4 and free_idx:
        cand.pop(rng.choice(free_idx))
    elif r < 0.65 and free_idx:
        i = rng.choice(free_idx)
        avail = [s for s in FREE_SITES if s not in used]
        cand[i] = (rng.choice(avail), cand[i][1])
    elif r < 0.85 and free_idx:
        i = rng.choice(free_idx)
        cand[i] = (cand[i][0], rng.choice(GR))
    elif core_idx:
        i = rng.choice(core_idx)
        cand[i] = (cand[i][0], rng.choice(GR))
    it += 1
    v = val(cand)
    if v is None:
        continue
    if v[0] >= cur_v[0] or rng.random() < math.exp((v[0] - cur_v[0]) / T):
        cur, cur_v = cand, v
        acc += 1
        if cur_v[1] > best_true + 1e-12:
            best, best_true = list(cur), cur_v[1]

res = m.evaluate(best)
design = {
    "author": "metropolis",
    "method": (f"core-fixed simulated annealing, core {CORE} fixed (grades free), free gauges annealed; "
               f"objective {mode}; seed {seed}, {seconds:g}s, {it} proposals; warm start {Path(start_path).name}"),
    "gauges": [{"site": int(s), "grade": g} for s, g in sorted(best)],
}
Path(out).write_text(json.dumps(design, indent=1) + "\n")
print(json.dumps({"seed": seed, "mode": mode, "iters": it, "accepted": acc, "score": res["score"],
                  "feasible": res["feasible"], "per_regime": res["per_regime"], "n": len(best),
                  "cost": res["cost"], "out": out}))
