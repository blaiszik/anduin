"""Physical, unit-invariance, and extreme-limit analysis of Mooser's 5 c=6-8 entries."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
df = pd.read_csv(ROOT / "data" / "abx3.csv")
ref = score.run_protocols(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"), cols)

mooser_entries = [
    ("bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("mooser_rational_c6", "rX/rB - (nA - rX/(rA - rB))/nB"),
    ("mooser_rational_c7", "rX/rB + (rB/rX)*(nX + rB/(rA - rB))"),
    ("mooser_rational_c8", "(rA + rX)/rB + (rB/rX)*(nX + rX/(rA - rB))"),
    ("mooser_radii_cv_c7", "(rB/rA)**rX - (rB + rX**(-rA))**(rB**(-rB))"),
    ("mooser_radii_loao_c7", "(exp(rB) - rA + rX**(rB**(-rA)))/sqrt(rX)"),
    # 3 physical synthesis tests: combining Mooser's (1/mu + nX*mu) with higher U-shape minimum
    ("synth1: (1/mu + nX*mu) + (rA/rB)/log(rA/rB) [C=9]", "rX/rB + nX*(rB/rX) + (rA/rB)/log(rA/rB)"),
    ("synth2: (1/mu + nX*mu) + Pauling U-min 2.414 [C=10]", "rX/rB + nX*(rB/rX) + rA/(2*rB) + rA/(rA - rB)"),
    ("synth3: (1/mu + nX*mu) + rA/rX + rB/(rA-rB) [C=8]", "rX/rB + rA/rX + (rB/rX)*(nX + rX/(rA - rB))"),
]

print(f"{'Name':<52} {'C':>2} {'full':>6} {'split':>6} {'cv':>6} {'loao':>6} | {'O':>5} {'F':>5} {'Cl':>5} {'Br':>5} {'I':>5} | vs_tau")
print("-" * 130)
for name, expr in mooser_entries:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    c = score.compare(r, ref)
    by = r["loao_by_anion"]
    print(
        f"{name:<52} {m.complexity:>2} {r['full']:>6.4f} {r['split']:>6.4f} {r['cv']:>6.4f} {r['loao']:>6.4f} | "
        f"{by['O']['balanced_accuracy']:>5.3f} {by['F']['balanced_accuracy']:>5.3f} {by['Cl']['balanced_accuracy']:>5.3f} "
        f"{by['Br']['balanced_accuracy']:>5.3f} {by['I']['balanced_accuracy']:>5.3f} | +{c['only_this_right']}/-{c['only_other_right']} p={c['p']:.2f}"
    )

# Unit-invariance test (Angstroms -> picometers, radii * 100)
cols_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in cols.items()}
print("\n--- Unit-invariance check (Angstroms -> picometers, radii * 100) ---")
for name, expr in mooser_entries[:6]:
    m = score.TrackA(expr)
    r_A = score.run_protocols(m, cols)
    r_pm = score.run_protocols(m, cols_pm)
    print(f"  {name:<24} A: cv={r_A['cv']:.4f} loao={r_A['loao']:.4f}  |  pm: cv={r_pm['cv']:.4f} loao={r_pm['loao']:.4f} (nan={r_pm['n_not_finite']})")

# Check A4+/B2+ oxides (CeTiO3, PuVO3, PuCrO3, AmVO3) under mooser_rational_c7 and mooser_rational_c8
print("\n--- 4-2-2 oxide perovskites under tau vs mooser_rational_c7 vs mooser_rational_c8 ---")
m7 = score.TrackA("rX/rB + (rB/rX)*(nX + rB/(rA - rB))")
m8 = score.TrackA("(rA + rX)/rB + (rB/rX)*(nX + rX/(rA - rB))")
st_t = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))").fit(cols)
st_7 = m7.fit(cols)
st_8 = m8.fit(cols)
df["tau_p"] = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))").predict(st_t, cols)
df["m7_p"] = m7.predict(st_7, cols)
df["m8_p"] = m8.predict(st_8, cols)
sub = df[(df["nA"] == 4) & (df["nB"] == 2) & (df["label"] == 1)]
print(sub[["compound", "label", "rA", "rB", "rX", "tau_p", "m7_p", "m8_p"]].to_string(index=False))

# Check Fluoride errors of mooser_rational_c8
print("\n--- Fluoride errors of mooser_rational_c8 ---")
f_err = df[(df["X"] == "F") & (df["m8_p"] != df["label"])]
print(f_err[["compound", "label", "nA", "nB", "rA", "rB", "rX", "tau_p", "m8_p"]].to_string(index=False))
