"""Probe threshold fragility of tau, rational U-shape variants, and simpler geometric forms."""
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

tau_vals = score.evaluate(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))").tree, cols)
df["tau"] = tau_vals

print("--- Compounds with tau in [4.10, 4.26] (showing threshold fragility!) ---")
band = df[(df["tau"] >= 4.10) & (df["tau"] <= 4.26)].sort_values("tau")
print(band[["compound", "label", "X", "nA", "nB", "rA", "rB", "rX", "tau"]].to_string(index=False))

print("\n--- Testing targeted geometric variants (12 physics-driven candidates) ---")
candidates = [
    ("REF: bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    # 1. Rational U-shape with shifted minimum (x_min = 1+sqrt(2)=2.414 or 2.75)
    ("G1: h2(x)=rA/(2*rB)+rB/(rA-rB) [C=10]", "rX/rB - nA*(nA - rA/(2*rB) - rB/(rA - rB))"),
    ("G2: h2(x)+1 [C=12]", "rX/rB - nA*(nA - 1 - rA/(2*rB) - rB/(rA - rB))"),
    ("G3: sqrt(rA/rB) + rB/(rA-rB) [C=9]", "rX/rB - nA*(nA - sqrt(rA/rB) - rB/(rA - rB))"),
    ("G4: sqrt(rA/rB) + rA/(rA-rB) [C=9]", "rX/rB - nA*(nA - sqrt(rA/rB) - rA/(rA - rB))"),
    # 2. Replacing (rA/rB)/log(rA/rB) with simpler single-term or lower-complexity forms
    ("G5: rX/rB - nA*(nA - rA/(rA - rB)) [C=6]", "rX/rB - nA*(nA - rA/(rA - rB))"),
    ("G6: rX/rB - nA*(nA - 1 - rA/(rA - rB)) [C=8]", "rX/rB - nA*(nA - 1 - rA/(rA - rB))"),
    ("G7: rX/rB - nA*(nA - 2 - rB/(rA - rB)) [C=8]", "rX/rB - nA*(nA - 2 - rB/(rA - rB))"),
    # 3. Anion-radius-aware modifications to tau (keeping C <= 8)
    ("G8: (rX - rB)/rB? no, try rX/rB - nA*(nA - (rA/rB)/log(rX/rB))", "rX/rB - nA*(nA - (rA/rB)/log(rX/rB))"),
    ("G9: rX/rB - nA*(nA - (rA/rB)/log(rA/rB)) with rX/rA -> (rX-rB)/rA?", "(rX/rB) - nA*(nA - (rA+rB)/(rA-rB))"),
    ("G10: rX/rB - nA*(nA - (rA/rB)/sqrt(rA/rB - 1)) [C=10]", "rX/rB - nA*(nA - (rA/rB)/sqrt(rA/rB - 1))"),
    # 4. Pure geometric scaling of octahedral + A-site (no log, C <= 8)
    ("G11: rX/rB - nA*(nA - rA/rB - rA/(rA - rB)) [C=8]", "rX/rB - nA*(nA - rA/rB - rA/(rA - rB))"),
    ("G12: (rX/rB) + (nA - rA/rB)**2 [C=6]", "rX/rB + (nA - rA/rB)**2"),
]

print(f"{'Name':<55} {'C':>2} {'full':>6} {'split':>6} {'cv':>6} {'loao':>6} | {'O':>5} {'F':>5} {'Cl':>5} {'Br':>5} {'I':>5} | vs_tau")
print("-" * 133)
for name, expr in candidates:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    c = score.compare(r, ref)
    by = r["loao_by_anion"]
    flag = "*" if (m.complexity <= 8 and r["loao"] > ref["loao"] and c["p"] >= 0.05) else " "
    print(
        f"{flag}{name:<54} {m.complexity:>2} {r['full']:>6.4f} {r['split']:>6.4f} {r['cv']:>6.4f} {r['loao']:>6.4f} | "
        f"{by['O']['balanced_accuracy']:>5.3f} {by['F']['balanced_accuracy']:>5.3f} {by['Cl']['balanced_accuracy']:>5.3f} "
        f"{by['Br']['balanced_accuracy']:>5.3f} {by['I']['balanced_accuracy']:>5.3f} | +{c['only_this_right']}/-{c['only_other_right']} p={c['p']:.2f}"
    )
