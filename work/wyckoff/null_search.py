"""Skeptic: (1) what a McNemar test can resolve at n=576; (2) how good the best of N random
tau-class formulas looks under the scorer's own threshold fit. Seeded, single process."""
import sys, math, random, time
sys.path.insert(0, ".")
import numpy as np
import score
from score import load, parse_expression, evaluate, fit_stump, apply_stump, take

# (1) minimal one-sided gap b-c needed for exact McNemar p<0.05 given d discordant compounds
def mcn_p(b, c):
    n = b + c; k = min(b, c)
    return min(1.0, 2*sum(math.comb(n, i) for i in range(k+1))/2.0**n)
print("discordant d -> smallest gap (in compounds, and pp of 576) with p<0.05")
for d in (6, 10, 20, 30, 40, 60, 80):
    for gap in range(1, d+1):
        if (d-gap) % 2: continue
        c = (d-gap)//2; b = d-c
        if mcn_p(b, c) < 0.05:
            print(f"  d={d:3d}: gap>={gap:2d} compounds = {100*gap/576:.2f} pp"); break

# (2) random formulas
cols = load(); y = cols["label"]; n = cols["n"]
tr = np.flatnonzero(cols["split"] == "train"); te = np.flatnonzero(cols["split"] == "test")
VARS = ["rA", "rB", "rX", "nA", "nB", "nX"]
rng = random.Random(20261213)
def gen(budget):
    # returns (string, cost) with cost <= budget
    if budget <= 0 or rng.random() < 0.25:
        if rng.random() < 0.85 or budget <= 0: return rng.choice(VARS), 0
        return str(rng.randint(1, 12)), 1
    r = rng.random()
    if r < 0.2:
        f = rng.choice(["log", "exp", "sqrt", "abs"]); s, c = gen(budget-1); return f"{f}({s})", c+1
    op = rng.choice(["+", "-", "*", "/", "**"])
    l, cl = gen(budget-1); rr, cr = gen(budget-1-cl)
    return f"({l}{op}{rr})", cl+cr+1
def cx(s):
    return parse_expression(s)
N = int(sys.argv[1]); t0 = time.time()
seen = {}; rows = []
tries = 0
while len(rows) < N:
    s, c = gen(8)
    tries += 1
    try:
        tree, comp, names = parse_expression(s)
    except Exception:
        continue
    if comp > 8 or comp < 3: continue
    with np.errstate(all="ignore"):
        v = evaluate(tree, cols)
    if np.isnan(v).mean() > 0.2 or np.nanstd(v) == 0: continue
    thr, side = fit_stump(v, y); full = (apply_stump(v, thr, side) == y).mean()
    thr2, side2 = fit_stump(v[tr], y[tr]); sp = (apply_stump(v[te], thr2, side2) == y[te]).mean()
    trainacc = (apply_stump(v[tr], thr2, side2) == y[tr]).mean()
    rows.append((full, trainacc, sp, comp, s))
    if time.time() - t0 > 420: break
R = np.array([(a, b, c) for a, b, c, _, _ in rows])
print(f"\nrandom valid formulas scored: {len(rows)} (generated {tries}), {time.time()-t0:.0f}s")
print("full-accuracy quantiles 50/90/99/99.9/max:", np.round(np.percentile(R[:,0], [50,90,99,99.9,100]), 4))
print("share >= 0.80 full:", (R[:,0] >= .8).mean(), " >= 0.90:", (R[:,0] >= .9).mean(), " >= 0.9167:", (R[:,0] >= .9167).mean())
best = max(rows, key=lambda r: r[0]); print("best full:", round(best[0],4), best[3], best[4])
# selection on train, report on test: top-k by train accuracy
order = np.argsort(-R[:,1])
for k in (1, 10, 100):
    sel = order[:k]
    print(f"top-{k} by train-acc: train {R[sel,1].mean():.4f}, test(116) {R[sel,2].mean():.4f}")
print("baseline test acc median over all formulas:", np.median(R[:,2]).round(4))
