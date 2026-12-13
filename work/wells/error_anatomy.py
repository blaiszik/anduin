"""Q3 Error Anatomy: compounds missed by ALL top Track A descriptors (universal error core)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
df = pd.read_csv(ROOT / "data" / "abx3.csv")

models = [
    ("tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("wells_p2", "rX/rB - nA*(nA - rA/(2*rB) - rA/(rA - rB))"),
    ("mooser_c7", "rX/rB + (rB/rX)*(nX + rB/(rA - rB))"),
    ("mooser_c8", "(rA + rX)/rB + (rB/rX)*(nX + rX/(rA - rB))"),
    ("mooser_loao7", "(exp(rB) - rA + rX**(rB**(-rA)))/sqrt(rX)"),
    ("mooser_cv7", "(rB/rA)**rX - (rB + rX**(-rA))**(rB**(-rB))"),
]

# Use cv_rate >= 0.5 (same criterion as score.py's compare())
wrong_mat = {}
for name, expr in models:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    wrong_mat[name] = r["cv_rate"] < 0.5
    df[f"err_{name}"] = wrong_mat[name]

err_cols = [f"err_{name}" for name, _ in models]
dimless_cols = ["err_tau", "err_wells_p2", "err_mooser_c7", "err_mooser_c8"]

df["n_wrong_all6"] = df[err_cols].sum(axis=1)
df["n_wrong_dimless4"] = df[dimless_cols].sum(axis=1)
df["rA_rB"] = df["rA"] / df["rB"]
df["rX_rB"] = df["rX"] / df["rB"]
df["mu"] = df["rB"] / df["rX"]
df["t"] = (df["rA"] + df["rX"]) / (np.sqrt(2) * (df["rB"] + df["rX"]))
df["err_type"] = np.where(df["label"] == 1, "FN", "FP")

print(f"Total compounds: {len(df)}")
for k in range(6, 0, -1):
    print(f"  Missed by >= {k}/6 top Track A models: {(df['n_wrong_all6'] >= k).sum()}")
print(f"  Missed by ALL 4 dimensionless models (tau, wells_p2, mooser_c7, mooser_c8): {(df['n_wrong_dimless4'] == 4).sum()}")

print("\n=== UNIVERSAL ERROR CORE: Missed by ALL 6 top Track A models ===")
u6 = df[df["n_wrong_all6"] == 6].sort_values(["X", "err_type", "nA", "compound"])
print(f"Count: {len(u6)} compounds ({(u6.err_type=='FN').sum()} FN, {(u6.err_type=='FP').sum()} FP)")
print(u6[["compound", "X", "nA", "nB", "err_type", "rA", "rB", "rX", "rA_rB", "mu", "t", "chiA", "chiB"]].to_string(index=False))

print("\n=== Missed by ALL 4 dimensionless models, but FIXED by at least one A-dep radii-only model ===")
u4_not6 = df[(df["n_wrong_dimless4"] == 4) & (df["n_wrong_all6"] < 6)].sort_values(["X", "err_type", "compound"])
print(f"Count: {len(u4_not6)} compounds")
if len(u4_not6):
    print(u4_not6[["compound", "X", "nA", "nB", "err_type", "rA", "rB", "rX", "rA_rB", "mu", "t", "err_mooser_loao7", "err_mooser_cv7"]].to_string(index=False))
