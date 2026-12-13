"""H6 check: where does the rho/(rho-1) substitution lose compounds that tau gets right?"""
import sys; sys.path.insert(0, ".")
import numpy as np, score as S
c = S.load(); y = c["label"]; rho = c["rA"]/c["rB"]
def right(e):
    m = S.TrackA(e); st = m.fit(c); return m.predict(st, c) == y
t = right("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"); a = right("rX/rB - nA*(nA - rA/(rA-rB))")
for lo, hi in [(1,1.3),(1.3,1.6),(1.6,2),(2,2.72),(2.72,4),(4,20)]:
    m=(rho>=lo)&(rho<hi)
    print(f"rho {lo}-{hi}: n={m.sum():3d}  tau right only={int((t&~a&m).sum()):3d}  taylor right only={int((a&~t&m).sum()):3d}")
