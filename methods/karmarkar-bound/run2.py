import sys, time, json
sys.path.insert(0, "methods/karmarkar-bound")
import numpy as np
from bound import solve, R
t0 = time.time()
res = {}
for mu in [(1,0,0),(0.95,0.05,0),(0.9,0,0.1),(0.85,0.1,0.05)]:
    ub, lo, x = solve(list(mu), iters=700)
    res[str(mu)] = (ub, lo)
    print(mu, "UB", round(ub,5), "val", round(lo,5), round(time.time()-t0,1), flush=True)
    if mu == (1,0,0):
        X = x.reshape(-1,3)
        print(" relaxed: cost-weighted grade mass", X.sum(0).round(2), "sites used", (X.sum(1)>0.05).sum())
json.dump(res, open("methods/karmarkar-bound/mu_results.json","w"))
