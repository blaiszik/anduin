"""Test four first-principles geometry & packing hypotheses against Bartel's tau."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
ref = score.run_protocols(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"), cols)

hypotheses = [
    # Reference
    ("REF: bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),

    # Hypothesis A: Attenuate octahedral rX/rB for large soft anions (I-)
    ("A1: log(rX/rB) instead of rX/rB", "log(rX/rB) - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("A2: sqrt(rX/rB) instead of rX/rB", "sqrt(rX/rB) - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("A3: rX/rB - rX/rA + nA*(f-nA) [C=10 check]", "rX/rB - rX/rA - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("A4: rX/(rA + rB) instead of rX/rB [C=9]", "rX/(rA + rB) - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("A5: 1/rB instead of rX/rB (remove rX!)", "1/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("A6: rA/rB - nA*(nA - ...) wait: (rX/rB)/rX = 1/rB; try rX/rB^2", "rX/rB**2 - nA*(nA - (rA/rB)/log(rA/rB))"),

    # Hypothesis B: Anion-aware cuboctahedral cage ratio instead of bare rA/rB
    ("B1: rX/rB - nA*(nA - 1/log((rA+rX)/(rB+rX)))", "rX/rB - nA*(nA - 1/log((rA+rX)/(rB+rX)))"),
    ("B2: rX/rB - nA*(nA - (rB+rX)/(rA-rB))", "rX/rB - nA*(nA - (rB+rX)/(rA-rB))"),
    ("B3: rX/rB - nA*(nA - (rA+rX)/(rA-rB))", "rX/rB - nA*(nA - (rA+rX)/(rA-rB))"),
    ("B4: rX/rB - nA*(nA - rX/(rA - rB))", "rX/rB - nA*(nA - rX/(rA - rB))"),
    ("B5: rX/rB + (rB+rX)/(rA+rX)", "rX/rB + (rB+rX)/(rA+rX)"),
    ("B6: rX/rB - nA*(nA - 1/(rA/rX))", "rX/rB - nA*(nA - rX/rA)"),

    # Hypothesis C: Rational U-shape with minimum at rA/rB = 2.0 (matching t=1!) instead of e=2.718
    ("C1: h(x)=x + 1/(x-1) in tau [C=8, no log!]", "rX/rB - nA*(nA - rA/rB - rB/(rA - rB))"),
    ("C2: h(x)=x + 1/(x-1) with sqrt(rX/rB) [C=9]", "sqrt(rX/rB) - nA*(nA - rA/rB - rB/(rA - rB))"),
    ("C3: h(x)=rA/rB + rX/(rA - rB) [C=8, no log!]", "rX/rB - nA*(nA - rA/rB - rX/(rA - rB))"),
    ("C4: h(x)=rA/rX + rB/(rA - rB) [C=8, AX3 limit!]", "rX/rB - nA*(nA - rA/rX - rB/(rA - rB))"),
    ("C5: h(x)=rA/rX + rX/(rA - rB) [C=8, AX3+cage!]", "rX/rB - nA*(nA - rA/rX - rX/(rA - rB))"),
    ("C6: pure rational, no rX/rB: rA/rX - nA*(nA - rA/rB - rB/(rA-rB))", "rA/rX - nA*(nA - rA/rB - rB/(rA - rB))"),
]

print(f"Evaluated {len(hypotheses)-1} physics-motivated candidates.")
print(f"{'Name':<52} {'C':>2} {'full':>6} {'split':>6} {'cv':>6} {'loao':>6} | {'O':>5} {'F':>5} {'Cl':>5} {'Br':>5} {'I':>5} | vs_tau")
print("-" * 130)
for name, expr in hypotheses:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    c = score.compare(r, ref)
    by = r["loao_by_anion"]
    flag = "*" if (m.complexity <= 8 and r["loao"] > ref["loao"] and c["p"] >= 0.05) else " "
    print(
        f"{flag}{name:<51} {m.complexity:>2} {r['full']:>6.4f} {r['split']:>6.4f} {r['cv']:>6.4f} {r['loao']:>6.4f} | "
        f"{by['O']['balanced_accuracy']:>5.3f} {by['F']['balanced_accuracy']:>5.3f} {by['Cl']['balanced_accuracy']:>5.3f} "
        f"{by['Br']['balanced_accuracy']:>5.3f} {by['I']['balanced_accuracy']:>5.3f} | +{c['only_this_right']}/-{c['only_other_right']} p={c['p']:.2f}"
    )
