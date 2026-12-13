"""Test rational AX3 close-packing + octahedral packing descriptors (complexity <= 8 and G2)."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
ref = score.run_protocols(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"), cols)

candidates = [
    ("REF: bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    # 1. Close-packed AX3 ratio (rA/rX) + cation separation (rA/(rA-rB)) [C=8, NO LOG!]
    ("P1: rX/rB - nA*(nA - rA/rX - rA/(rA - rB)) [C=8]", "rX/rB - nA*(nA - rA/rX - rA/(rA - rB))"),
    # 2. Pauling x_min=1+sqrt(2) rational form [C=10, NO LOG!]
    ("P2: rX/rB - nA*(nA - rA/(2*rB) - rA/(rA - rB)) [C=10]", "rX/rB - nA*(nA - rA/(2*rB) - rA/(rA - rB))"),
    # 3. What if rA/rX is paired with rX/(rA - rB)? [C=8]
    ("P3: rX/rB - nA*(nA - rA/rX - rX/(rA - rB)) [C=8]", "rX/rB - nA*(nA - rA/rX - rX/(rA - rB))"),
    # 4. What if octahedral + AX3 close-packing: (rX/rB + rA/rX) with rA/(rA-rB) [C=8]
    ("P4: rX/rB + rA/rX - nA*(nA - rA/(rA - rB)) [C=8]", "rX/rB + rA/rX - nA*(nA - rA/(rA - rB))"),
    # 5. Superlinear octahedral (rX/rB)**2 with simpler A-site rA/(rA-rB) [C=8]
    ("P5: (rX/rB)**2 - nA*(nA - rA/(rA - rB)) [C=8]", "(rX/rB)**2 - nA*(nA - rA/(rA - rB))"),
    # 6. Octahedral + Goldschmidt-like (rA+rX)/(rB+rX) with rA/(rA-rB)
    ("P6: rX/rB - nA*(nA - sqrt(rA/rB) - rA/(rA - rB)) [C=9]", "rX/rB - nA*(nA - sqrt(rA/rB) - rA/(rA - rB))"),
    # 7. Exact C1 from earlier for comparison [C=8]
    ("C1: rX/rB - nA*(nA - rA/rB - rB/(rA - rB)) [C=8]", "rX/rB - nA*(nA - rA/rB - rB/(rA - rB))"),
    # 8. What if we replace rX/rB in P1 with rX/(rB) and drop outer nA? [C=7]
    ("P7: rX/rB - (nA - rA/rX - rA/(rA - rB)) [C=7]", "rX/rB - (nA - rA/rX - rA/(rA - rB))"),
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
