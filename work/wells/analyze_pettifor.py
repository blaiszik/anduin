"""Physical & extreme-limit critique of Pettifor's c=3 and c=4 Prospector hits."""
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

entries = [
    ("pettifor_tau6_c3_ratio", "((rX/rA)-rB)/nA"),
    ("pettifor_radii_c4_log", "(log(rX)/rB)**(rA-rB)"),
    # Dimensionless translations of Pettifor's hits (physics-driven, 4 checks)
    ("dimless_c3: (rX/rA - rB/rX)/nA [C=4]", "(rX/rA - rB/rX)/nA"),
    ("dimless_c3_alt: (rX/rB - rA/rX)/nA [C=4]", "(rX/rB - rA/rX)/nA"),
    ("dimless_c4_switch: (rX/(2*rB))**(rA/rB) [C=5]", "(rX/(2*rB))**(rA/rB)"),
    ("dimless_c4_switch_nA: (rX/(2*rB))**(rA/rB)/nA [C=6]", "(rX/(2*rB))**(rA/rB)/nA"),
    ("dimless_c4_switch_nA2: (rX/(2*rB))**(rA/rB) - nA [C=6]", "(rX/(2*rB))**(rA/rB) - nA"),
]

print(f"{'Name':<56} {'C':>2} {'full':>6} {'cv':>6} {'loao':>6} | {'O':>5} {'F':>5} {'Cl':>5} {'Br':>5} {'I':>5} | thr")
print("-" * 125)
for name, expr in entries:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    by = r["loao_by_anion"]
    print(
        f"{name:<56} {m.complexity:>2} {r['full']:>6.4f} {r['cv']:>6.4f} {r['loao']:>6.4f} | "
        f"{by['O']['balanced_accuracy']:>5.3f} {by['F']['balanced_accuracy']:>5.3f} {by['Cl']['balanced_accuracy']:>5.3f} "
        f"{by['Br']['balanced_accuracy']:>5.3f} {by['I']['balanced_accuracy']:>5.3f} | {r['side']} {r['threshold']:.4f}"
    )

# Unit-invariance test: scale all radii rA, rB, rX by 100 (Angstroms -> picometers)
cols_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in cols.items()}
print("\n--- Unit-invariance check (Angstroms -> picometers, radii * 100) ---")
for name, expr in [
    ("bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("wells_pauling_rational", "rX/rB - nA*(nA - rA/(2*rB) - rA/(rA - rB))"),
    ("pettifor_tau6_c3_ratio", "((rX/rA)-rB)/nA"),
    ("pettifor_radii_c4_log", "(log(rX)/rB)**(rA-rB)"),
    ("dimless_c3: (rX/rA - rB/rX)/nA", "(rX/rA - rB/rX)/nA"),
    ("dimless_c4_switch: (rX/(2*rB))**(rA/rB)", "(rX/(2*rB))**(rA/rB)"),
]:
    m = score.TrackA(expr)
    r_A = score.run_protocols(m, cols)
    r_pm = score.run_protocols(m, cols_pm)
    print(f"  {name:<42} A: cv={r_A['cv']:.4f} loao={r_A['loao']:.4f}  |  pm: cv={r_pm['cv']:.4f} loao={r_pm['loao']:.4f} (nan={r_pm['n_not_finite']})")

# Extreme-limit test for Pettifor's two hits
print("\n--- Extreme-limit predictions (using full-fit threshold) ---")
extremes = [
    ("Tiny B (rA=1.8, rB=0.10, rX=1.4, nA=1) [impossible]", 1.8, 0.10, 1.4, 1),
    ("Huge A / hex (rA=3.0, rB=0.75, rX=1.4, nA=1) [non-perov]", 3.0, 0.75, 1.4, 1),
    ("rA == rB (rA=0.9, rB=0.9, rX=1.4, nA=3) [non-perov]", 0.9, 0.9, 1.4, 3),
    ("Small anion rX=0.9 A (rA=1.2, rB=0.5, rX=0.9, nA=2)", 1.2, 0.5, 0.9, 2),
    ("High charge nA=6 (rA=1.0, rB=0.5, rX=1.4, nA=6)", 1.0, 0.5, 1.4, 6),
]
for label, rA, rB, rX, nA in extremes:
    row = {"n": 1, "rA": np.array([rA]), "rB": np.array([rB]), "rX": np.array([rX]), "nA": np.array([float(nA)])}
    outs = []
    for ename, expr in [("tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
                        ("c3_ratio", "((rX/rA)-rB)/nA"),
                        ("c4_log", "(log(rX)/rB)**(rA-rB)")]:
        m = score.TrackA(expr)
        st = m.fit(cols)
        val = score.evaluate(m.tree, row)[0]
        pred = int(m.predict(st, row)[0])
        outs.append(f"{ename}={val:.3f} ({'+' if pred==1 else '-'})")
    print(f"  {label:<56} -> " + "  |  ".join(outs))
