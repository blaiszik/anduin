"""Dissect Bartel's tau: ablations, component roles, and anion-family geometry."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
ref = score.run_protocols(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"), cols)

ablations = [
    ("tau (full)", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    # 1. Single components
    ("only rX/rB (inv octahedral)", "rX/rB"),
    ("only (rA/rB)/log(rA/rB)", "(rA/rB)/log(rA/rB)"),
    ("only rA/rB", "rA/rB"),
    ("only Goldschmidt t", "(rA + rX)/(sqrt(2)*(rB + rX))"),
    ("only |t - 1| approx: abs((rA+rX)/(rB+rX) - 1)", "abs((rA+rX)/(rB+rX) - 1)"),
    # 2. Removing pieces of tau
    ("drop rX/rB", "-nA*(nA - (rA/rB)/log(rA/rB))"),
    ("drop outer nA", "rX/rB - (nA - (rA/rB)/log(rA/rB))"),
    ("drop inner nA (i.e. nA^2)", "rX/rB + nA*(rA/rB)/log(rA/rB)"),
    ("drop all nA (nA=1)", "rX/rB + (rA/rB)/log(rA/rB)"),
    ("drop all nA (nA=2)", "rX/rB + 2*(rA/rB)/log(rA/rB)"),
    ("drop log: rX/rB - nA*(nA - rA/rB)", "rX/rB - nA*(nA - rA/rB)"),
    ("drop num rA/rB: rX/rB - nA*(nA - 1/log(rA/rB))", "rX/rB - nA*(nA - 1/log(rA/rB))"),
    ("replace rX/rB with rX/rA", "rX/rA - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("replace rX/rB with rB/rX", "rB/rX - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("replace nA with nB", "rX/rB - nB*(nB - (rA/rB)/log(rA/rB))"),
    ("replace nA with -nX", "rX/rB + nX*(-nX - (rA/rB)/log(rA/rB))"),
    ("replace inner nA with 2", "rX/rB - nA*(2 - (rA/rB)/log(rA/rB))"),
    ("replace inner nA with 3", "rX/rB - nA*(3 - (rA/rB)/log(rA/rB))"),
    ("replace inner nA with nB", "rX/rB - nA*(nB - (rA/rB)/log(rA/rB))"),
    ("replace inner nA with -nX", "rX/rB - nA*(-nX - (rA/rB)/log(rA/rB))"),
    ("replace outer nA with -nX", "rX/rB + nX*(nA - (rA/rB)/log(rA/rB))"),
    # 3. Replacing x/log(x) with simple algebraic U-shape or divergence at x->1
    ("x/log(x) -> 1/(rA/rB - 1)", "rX/rB - nA*(nA - 1/(rA/rB - 1))"),
    ("x/log(x) -> (rA/rB)/(rA/rB - 1)", "rX/rB - nA*(nA - rA/(rA - rB))"),
    ("x/log(x) -> rB/(rA - rB) + rA/rB", "rX/rB + rB/(rA - rB) + rA/rB"),
]

print(f"{'Name':<48} {'C':>2} {'full':>6} {'split':>6} {'cv':>6} {'loao':>6} | {'O':>5} {'F':>5} {'Cl':>5} {'Br':>5} {'I':>5} | vs_tau")
print("-" * 125)
for name, expr in ablations:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    c = score.compare(r, ref)
    by = r["loao_by_anion"]
    print(
        f"{name:<48} {m.complexity:>2} {r['full']:>6.4f} {r['split']:>6.4f} {r['cv']:>6.4f} {r['loao']:>6.4f} | "
        f"{by['O']['balanced_accuracy']:>5.3f} {by['F']['balanced_accuracy']:>5.3f} {by['Cl']['balanced_accuracy']:>5.3f} "
        f"{by['Br']['balanced_accuracy']:>5.3f} {by['I']['balanced_accuracy']:>5.3f} | +{c['only_this_right']}/-{c['only_other_right']} p={c['p']:.2f}"
    )

# Also inspect per-anion geometry distributions for perovskites vs non-perovskites
df = pd.read_csv(ROOT / "data" / "abx3.csv")
df["rA_rB"] = df["rA"] / df["rB"]
df["rX_rB"] = df["rX"] / df["rB"]
df["rA_rX"] = df["rA"] / df["rX"]
df["t"] = (df["rA"] + df["rX"]) / (np.sqrt(2) * (df["rB"] + df["rX"]))
df["f_x"] = df["rA_rB"] / np.log(df["rA_rB"])
df["tau"] = df["rX_rB"] - df["nA"] * (df["nA"] - df["f_x"])

print("\n--- Per-anion median (min..max) for PEROVSKITES (label=+1) ---")
for x in score.ANIONS:
    g = df[(df["X"] == x) & (df["label"] == 1)]
    print(
        f"  {x:<2} (n={len(g):<3}): "
        f"rX/rB={g.rX_rB.median():.2f} ({g.rX_rB.min():.2f}..{g.rX_rB.max():.2f})  "
        f"rA/rB={g.rA_rB.median():.2f} ({g.rA_rB.min():.2f}..{g.rA_rB.max():.2f})  "
        f"t={g.t.median():.3f} ({g.t.min():.3f}..{g.t.max():.3f})  "
        f"tau={g.tau.median():.2f} ({g.tau.min():.2f}..{g.tau.max():.2f})"
    )

print("\n--- Per-anion median (min..max) for NON-PEROVSKITES (label=-1) ---")
for x in score.ANIONS:
    g = df[(df["X"] == x) & (df["label"] == -1)]
    print(
        f"  {x:<2} (n={len(g):<3}): "
        f"rX/rB={g.rX_rB.median():.2f} ({g.rX_rB.min():.2f}..{g.rX_rB.max():.2f})  "
        f"rA/rB={g.rA_rB.median():.2f} ({g.rA_rB.min():.2f}..{g.rA_rB.max():.2f})  "
        f"t={g.t.median():.3f} ({g.t.min():.3f}..{g.t.max():.3f})  "
        f"tau={g.tau.median():.2f} ({g.tau.min():.2f}..{g.tau.max():.2f})"
    )
