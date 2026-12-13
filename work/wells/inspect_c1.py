"""Inspect C1 (rational U-shape) vs tau errors, and plot/tabulate the (rX/rB, rA/rB, nA) geometry."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
df = pd.read_csv(ROOT / "data" / "abx3.csv")

tau_m = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
c1_m = score.TrackA("rX/rB - nA*(nA - rA/rB - rB/(rA - rB))")

tau_res = score.run_protocols(tau_m, cols)
c1_res = score.run_protocols(c1_m, cols)

df["tau"] = score.evaluate(tau_m.tree, cols)
df["c1"] = score.evaluate(c1_m.tree, cols)
df["rA_rB"] = df["rA"] / df["rB"]
df["rX_rB"] = df["rX"] / df["rB"]
df["t"] = (df["rA"] + df["rX"]) / (np.sqrt(2) * (df["rB"] + df["rX"]))
df["tau_ok"] = tau_res["cv_rate"] >= 0.5
df["c1_ok"] = c1_res["cv_rate"] >= 0.5

print(f"tau full thr={tau_res['threshold']:.4f}, c1 full thr={c1_res['threshold']:.4f}")

print("\n--- C1 RIGHT where tau WRONG (24 compounds) ---")
g = df[df["c1_ok"] & ~df["tau_ok"]].sort_values(["X", "label", "rA_rB"])
print(g[["compound", "label", "X", "nA", "nB", "rA_rB", "rX_rB", "t", "tau", "c1"]].to_string(index=False))

print("\n--- C1 WRONG where tau RIGHT (50 compounds, grouped by X & nA) ---")
g2 = df[~df["c1_ok"] & df["tau_ok"]].sort_values(["X", "nA", "rA_rB"])
print(g2.groupby(["X", "nA", "label"]).size())
print("\nSample of C1 wrong where tau right (first 30):")
print(g2[["compound", "label", "X", "nA", "nB", "rA_rB", "rX_rB", "t", "tau", "c1"]].head(30).to_string(index=False))
