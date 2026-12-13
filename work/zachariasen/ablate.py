"""Take tau apart: the charge terms and the logarithm. Run from the repo root.

Hypotheses written before any of these were scored (Zachariasen, 2026-12-13):
 H1  The logarithm is a smooth stand-in for rho/(rho-1) = rA/(rA-rB): ln(rho) ~ rho-1 near
     rho=1, where the size match matters. Replacing (rA/rB)/log(rA/rB) by rA/(rA-rB) should
     keep cv within noise at complexity 6. It should differ only at large rho (tiny B).
 H2  Charges are fully fixed by (anion family, nA) here, since nB = 3|nX| - nA. So -nA^2 is a
     per-charge-class threshold offset (perovskite when rX/rB + nA*f(rho) < 4.18 + nA^2).
     Dropping it should hurt badly, because oxides with nA=1,2,3 have very different base rates.
 H3  The nA multiplier on the rho term sets how much the A-size mismatch counts per class.
     Weaker than H2; dropping it should cost a little.
 H4  Without charges, a radius-only formula cannot separate halides (nA=1) from oxides
     (nA=1..3) on one threshold, and cv falls well below tau.
 H5  (written after H1-H4 were scored, before H5 was) The offset should be the A-X Coulomb
     product nA*|nX|, not nA^2: same order among oxides (2,4,6) but halides (1) move relative to
     oxides. Control: charge through the anion alone, nX, which cannot separate oxide nA classes.
 H6  (written after H1 failed) rho/ln(rho) matters because it is U-shaped with its minimum at
     rho=e: it flattens for rho in 2..4 where rho/(rho-1) keeps falling. Check by where the
     compounds sit in rho, not by more forms.
Every form scored is listed below; the count is the search size.
"""
import sys; sys.path.insert(0, ".")
import numpy as np, score as S

FORMS = [
    ("tau",            "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("H1 taylor",      "rX/rB - nA*(nA - rA/(rA-rB))"),
    ("H1 1/log",       "rX/rB - nA*(nA - 1/log(rA/rB))"),
    ("H1 no rho fn",   "rX/rB - nA*(nA - rA/rB)"),
    ("H2 no nA^2",     "rX/rB + nA*(rA/rB)/log(rA/rB)"),
    ("H2 nA not nA^2", "rX/rB - nA*(1 - (rA/rB)/log(rA/rB))"),
    ("H3 no nA mult",  "rX/rB - nA*nA + (rA/rB)/log(rA/rB)"),
    ("H4 no charge",   "rX/rB + (rA/rB)/log(rA/rB)"),
    ("H1+H2 taylor, no nA^2", "rX/rB + nA*rA/(rA-rB)"),
    ("H5 nA*nX offset",  "rX/rB + nA*(nX + (rA/rB)/log(rA/rB))"),
    ("H5 control nX only", "rX/rB - nX*(nX + (rA/rB)/log(rA/rB))"),
]

c = S.load()
ref = S.run_protocols(S.TrackA(FORMS[0][1]), c)
print(f"{'name':24s} cx  full   cv     loao   O     F     Cl    Br    I     vs tau (only this/only tau, p)")
for name, e in FORMS:
    m = S.TrackA(e)
    r = S.run_protocols(m, c)
    a, b, p = S.mcnemar(r["cv_rate"] >= 0.5, ref["cv_rate"] >= 0.5)
    la = " ".join(f"{r['loao_by_anion'][x]['balanced_accuracy']:.3f}" for x in S.ANIONS)
    print(f"{name:24s} {m.complexity:2d}  {r['full']:.3f}  {r['cv']:.3f}  {r['loao']:.3f}  {la}   {a}/{b} p={p:.3g}  [{r['side']} {r['threshold']:.3g}, nan={r['n_not_finite']}]")
print("forms scored:", len(FORMS))

rho = c["rA"]/c["rB"]; y = c["label"]
print("\nH6: compounds by rho bin (n, perovskites)")
for lo, hi in [(1,1.3),(1.3,1.6),(1.6,2),(2,2.72),(2.72,4),(4,20)]:
    m=(rho>=lo)&(rho<hi); print(f"  rho {lo}-{hi}: n={m.sum():3d} perov={(y[m]==1).sum():3d}")
