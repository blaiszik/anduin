"""Karmarkar upper bound on score = min_r F_r.

Relaxation: each site i picks a convex mixture x[i,g] (g in A,B,C) with y_i = sum_g x[i,g] <= 1.
Precision p_i^r = sum_g x[i,g] / noise_var[g][r].  Cost sum x[i,g]*(grade_cost[g]+access_i) <= budget,
sum y_i <= max_gauges, y_i + y_j <= 1 for same-reach pairs closer than min_gap.  (Relay dropped.)
F_r(p) = tr(G (K+diag(1/p))^-1)/T is concave in p (reduction of posterior variance in the
information form).  Every integer design is a feasible vertex, so
   max_design min_r F_r  <=  max_x min_r F_r(x)  <=  max_x sum_r mu_r F_r(x)  for any mu in simplex.
Frank-Wolfe on the concave objective gives a certified bound at every iterate:  F(x) + max_s grad.(s-x).
"""
import sys, json, time
import numpy as np
from scipy.optimize import linprog
from gauge.model import Model

m = Model.load()
R = m.regime_names
Gs = ["A", "B", "C"]
n = m.n
cost_g = np.array([m.grades[g]["cost"] for g in Gs], float)
prec = {r: np.array([1.0 / m.grades[g]["noise_var"][r] for g in Gs]) for r in R}
pairs = [(i, j) for i in range(n) for j in range(i) if m.same_reach[i, j] and m.site_dist[i, j] < m.min_gap_km - 1e-9]

# constraints on x flattened (i*3+g)
A_ub, b_ub = [], []
row = np.zeros(3 * n)
for i in range(n):
    for g in range(3):
        row[3 * i + g] = cost_g[g] + m.access[i]
A_ub.append(row.copy()); b_ub.append(m.budget)
if "lic" not in sys.argv[1:] or True:
    r_ = np.ones(3 * n); A_ub.append(r_); b_ub.append(m.max_gauges)
for i in range(n):
    r_ = np.zeros(3 * n); r_[3 * i:3 * i + 3] = 1; A_ub.append(r_); b_ub.append(1)
for i, j in pairs:
    r_ = np.zeros(3 * n); r_[3 * i:3 * i + 3] = 1; r_[3 * j:3 * j + 3] = 1; A_ub.append(r_); b_ub.append(1)
A_ub = np.array(A_ub); b_ub = np.array(b_ub)


def Fgrad(r, x):
    X = x.reshape(n, 3)
    p = X @ prec[r]
    K, G = m.K[r], m.G[r]
    C = np.linalg.inv(p[:, None] * K + np.eye(n))  # (PK+I)^-1
    M = C * p[None, :]  # C P
    F = np.trace(G @ M) / m.T[r]
    # grad_i = c_i^T G c_i, c_i = C e_i
    gp = np.einsum("ji,jk,ki->i", C, G, C) / m.T[r]
    gx = np.outer(gp, prec[r]).ravel()  # dF/dx[i,g]
    return F, gx


def solve(mu, iters=400, tag=""):
    x = np.zeros(3 * n)
    best_ub = 1e9
    for t in range(iters):
        Fs, gs = zip(*[Fgrad(r, x) for r in R])
        F = sum(mu[k] * Fs[k] for k in range(3))
        g = sum(mu[k] * gs[k] for k in range(3))
        res = linprog(-g, A_ub=A_ub, b_ub=b_ub, bounds=(0, 1), method="highs")
        s = res.x
        ub = F + g @ (s - x)
        best_ub = min(best_ub, ub)
        # line search by golden-ish: evaluate few step sizes
        cands = [2.0 / (t + 2)] + [a for a in (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)]
        bestv, bestg = -1, 0
        for a in cands:
            xv = x + a * (s - x)
            v = sum(mu[k] * Fgrad(r, xv)[0] for k, r in enumerate(R))
            if v > bestv: bestv, bestg = v, a
        x = x + bestg * (s - x)
        if best_ub - F < 2e-4: break
    return best_ub, F, x


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for k, r in enumerate(R):
        mu = [0, 0, 0]; mu[k] = 1
        ub, lo, x = solve(mu, iters=150)
        out[r] = ub
        print(r, "single-regime UB", round(ub, 5), "relaxed value", round(lo, 5), round(time.time() - t0, 1), flush=True)
    json.dump(out, open("methods/karmarkar-bound/single.json", "w"))
