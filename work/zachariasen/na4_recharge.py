"""Sensitivity check, not a data change: the 7 A4+/B2+ perovskites in data/abx3.csv
(CeTiO3, CeVO3, CeCrO3, CeFeO3, PuVO3, PuCrO3, AmVO3) are read as A3+/B3+ in the
literature on orthoferrite/orthochromite-type perovskites. Recompute tau with nA=nB=3 and
Shannon radii from data/shannon_radii.csv: B3+ CN6 (Fe3+ HS); A3+ at the largest CN the
table has (Ce3+ CN12 1.34, Am3+ CN8 1.09, Pu3+ CN6 1.00; the last two understate rA).
Threshold: tau's own 4.184 (fitted on all 576)."""
import math
rB3 = {"Ti": 0.67, "V": 0.64, "Cr": 0.615, "Fe": 0.645}
rA3 = {"Ce": 1.34, "Am": 1.09, "Pu": 1.00}
rows = [("CeTiO3","Ce","Ti",1.14,0.86),("CeVO3","Ce","V",1.14,0.79),("CeCrO3","Ce","Cr",1.14,0.80),
        ("CeFeO3","Ce","Fe",1.14,0.78),("PuVO3","Pu","V",0.96,0.79),("PuCrO3","Pu","Cr",0.96,0.80),
        ("AmVO3","Am","V",0.95,0.79)]
tau = lambda rA, rB, rX, nA: rX/rB - nA*(nA - (rA/rB)/math.log(rA/rB))
for name, A, B, rA, rB in rows:
    t4 = tau(rA, rB, 1.40, 4); t3 = tau(rA3[A], rB3[B], 1.40, 3)
    print(f"{name:8s} as given (4+/2+): tau={t4:6.3f} {'perov' if t4<4.184 else 'NOT'}   as 3+/3+: tau={t3:6.3f} {'perov' if t3<4.184 else 'NOT'}")
