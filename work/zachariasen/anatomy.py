"""Where tau errs, by anion and A-site charge. Run from the repo root."""
import sys; sys.path.insert(0, ".")
import numpy as np, score as S
c = S.load()
tree, cx, _ = S.parse_expression("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
v = S.evaluate(tree, c)
th, side = S.fit_stump(v, c["label"])
pred = S.apply_stump(v, th, side)
wrong = pred != c["label"]
print("threshold", th, side)
print("\ncounts n / perovskites / tau errors by X x nA")
for X in S.ANIONS:
    for nA in (1, 2, 3):
        m = (c["X"] == X) & (c["nA"] == nA)
        if m.sum():
            print(f"{X:3s} nA={nA}  n={m.sum():4d}  perov={int((c['label'][m]==1).sum()):4d}  err={int(wrong[m].sum()):3d}")
print("\nnB by X x nA:")
for X in S.ANIONS:
    for nA in (1,2,3):
        m=(c["X"]==X)&(c["nA"]==nA)
        if m.sum(): print(X, nA, sorted(set(c["nB"][m].astype(int))))
rho = c["rA"]/c["rB"]
print("\nrho range", rho.min(), rho.max(), " n rho<1:", (rho<1).sum(), " n rho<1.2:", (rho<1.2).sum())
print("\nerrors, sorted by distance from threshold:")
idx = np.where(wrong)[0]
for i in idx[np.argsort(np.abs(v[idx]-th))]:
    print(f"{c['compound'][i]:12s} lab={c['label'][i]:+d} X={c['X'][i]:2s} nA={int(c['nA'][i])} nB={int(c['nB'][i])} rho={rho[i]:.3f} rX/rB={c['rX'][i]/c['rB'][i]:.2f} tau={v[i]:.3f}")
