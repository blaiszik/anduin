"""Round 2: split on nA (exact number of A gauges), bound F_low (or chosen regime) per nA.
Valid: any integer design has some nA in 0..6, and sum_i x[i,A]=nA holds for it, so
max_design F_r <= max_nA UB_r(nA).  Usage: python run3.py REGIME NA [ITERS] [maxA_cap]
 NA may be 'le1' to bound designs with at most one A (sum x_A <= 1)."""
import sys, time, json
sys.path.insert(0, "methods/karmarkar-bound")
import numpy as np
from scipy.optimize import linprog
import bound as B

reg = sys.argv[1]; na = sys.argv[2]; iters = int(sys.argv[3]) if len(sys.argv) > 3 else 300
n, m = B.n, B.m
k = B.R.index(reg)
rowA = np.zeros(3 * n); rowA[0::3] = 1
if na == "le1":
    A_ub = np.vstack([B.A_ub, rowA]); b_ub = np.append(B.b_ub, 1); A_eq = None; b_eq = None
else:
    A_ub, b_ub = B.A_ub, B.b_ub; A_eq = rowA[None, :]; b_eq = [float(na)]
t0 = time.time(); x = np.zeros(3 * n); best_ub = 1e9
# start feasible for the equality: use LP vertex
res0 = linprog(np.zeros(3 * n), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
if res0.status != 0:
    print(reg, na, "INFEASIBLE"); sys.exit()
x = res0.x
for t in range(iters):
    F, g = B.Fgrad(reg, x)
    res = linprog(-g, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
    s = res.x
    ub = F + g @ (s - x); best_ub = min(best_ub, ub)
    bv, ba = -1, 0
    for a in [2.0/(t+2), 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
        v = B.Fgrad(reg, x + a*(s-x))[0]
        if v > bv: bv, ba = v, a
    x = x + ba*(s-x)
    if best_ub - F < 2e-4 or time.time() - t0 > 70: break
print(reg, "nA", na, "UB", round(best_ub, 5), "value", round(F, 5), "its", t+1, round(time.time()-t0, 1), flush=True)
with open("methods/karmarkar-bound/run3.jsonl", "a") as fh:
    fh.write(json.dumps({"regime": reg, "nA": na, "ub": best_ub, "val": F, "its": t+1}) + "\n")
