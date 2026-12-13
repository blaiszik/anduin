"""Best-first branch and bound on site presence y_i for the F_r relaxation (relay dropped).
Node = sets fixed-out (y_i=0) and fixed-in (y_i=1). UB from certified Frank-Wolfe gap.
Global bound = max(incumbent, max UB over open nodes); nodes with UB <= incumbent are pruned
(they cannot beat the best known score, and score <= F_r).  Usage: bnb.py REGIME NA(le1|k|any) SECONDS"""
import sys, time, json, heapq
sys.path.insert(0, "methods/karmarkar-bound")
import numpy as np
from scipy.optimize import linprog
import bound as B
reg, na, TL = sys.argv[1], sys.argv[2], float(sys.argv[3]); INC = 0.451138
n = B.n
rowA = np.zeros(3*n); rowA[0::3] = 1
A_ub, b_ub, A_eq, b_eq = B.A_ub, B.b_ub, None, None
if na == "le1": A_ub = np.vstack([A_ub, rowA]); b_ub = np.append(b_ub, 1)
elif na != "any": A_eq = rowA[None, :]; b_eq = [float(na)]
def node(out, inn, iters=120):
    lo = np.zeros(3*n); hi = np.ones(3*n)
    for i in out: hi[3*i:3*i+3] = 0
    Ae = A_eq; be = b_eq
    for i in inn:
        r = np.zeros(3*n); r[3*i:3*i+3] = 1
        Ae = r[None, :] if Ae is None else np.vstack([Ae, r]); be = ([1.0] if be is None else list(be) + [1.0])
    bnds = list(zip(lo, hi))
    r0 = linprog(np.zeros(3*n), A_ub=A_ub, b_ub=b_ub, A_eq=Ae, b_eq=be, bounds=bnds, method="highs")
    if r0.status != 0: return None
    x = r0.x; best = 1e9
    for t in range(iters):
        F, g = B.Fgrad(reg, x)
        s = linprog(-g, A_ub=A_ub, b_ub=b_ub, A_eq=Ae, b_eq=be, bounds=bnds, method="highs").x
        best = min(best, F + g @ (s - x))
        bv, ba = -1, 0
        for a in (2.0/(t+2), .05, .15, .4, 1.0):
            v = B.Fgrad(reg, x + a*(s-x))[0]
            if v > bv: bv, ba = v, a
        x = x + ba*(s-x)
        if best - F < 5e-4 or best < INC: break
    return best, x
t0 = time.time(); cnt = 0
r = node([], []); heap = [(-r[0], 0, [], [], r[1])]; done_max = 0.0
while heap and time.time() - t0 < TL:
    ub, _, out, inn, x = heapq.heappop(heap); ub = -ub
    if ub <= INC: continue
    y = x.reshape(n, 3).sum(1)
    cand = [(abs(y[i]-0.5)*-1, i) for i in range(n) if i not in out and i not in inn and 0.03 < y[i] < 0.97]
    if not cand: done_max = max(done_max, ub); continue
    # branch on the site with largest y among fractional ones
    i = max(cand, key=lambda c: y[c[1]] if y[c[1]] < 0.97 else 0)[1]
    for o2, i2 in ((out+[i], inn), (out, inn+[i])):
        rr = node(o2, i2); cnt += 1
        if rr and rr[0] > INC: heapq.heappush(heap, (-rr[0], cnt, o2, i2, rr[1]))
open_max = max([-h[0] for h in heap] + [done_max, INC])
print(reg, na, "nodes", cnt, "open", len(heap), "global UB", round(open_max, 5), "t", round(time.time()-t0, 1))
with open("methods/karmarkar-bound/bnb.jsonl", "a") as fh:
    fh.write(json.dumps({"regime": reg, "nA": na, "nodes": cnt, "open": len(heap), "ub": open_max}) + "\n")
