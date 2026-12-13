"""Q3: Exact & near-exact (r, n) collisions with opposite labels + electronegativity (chi) check."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

df = pd.read_csv(ROOT / "data" / "abx3.csv")
cols = score.load()
ref = score.run_protocols(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"), cols)
df["tau"] = score.evaluate(score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))").tree, cols)

# 1. Exact duplicates in (nA, nB, nX, rA, rB, rX) with conflicting labels
key_cols = ["nA", "nB", "nX", "rA", "rB", "rX"]
exact_conflicts = []
unavoidable_errors = 0
for key, g in df.groupby(key_cols):
    if g["label"].nunique() > 1:
        n_pos = int((g["label"] == 1).sum())
        n_neg = int((g["label"] == -1).sum())
        unavoidable_errors += min(n_pos, n_neg)
        exact_conflicts.append((key, g))

print(f"Exact (nA,nB,nX,rA,rB,rX) collision groups with opposite labels: {len(exact_conflicts)}")
print(f"Strictly unavoidable errors for ANY (r, n) function: {unavoidable_errors} / {len(df)} "
      f"(Bayes ceiling <= {1 - unavoidable_errors/len(df):.4f})")
for key, g in exact_conflicts:
    print(f"\n  Group {dict(zip(key_cols, key))}:")
    print(g[["compound", "label", "X", "chiA", "chiB", "chiX", "tau"]].to_string(index=False))

# 2. Near-exact collisions: same (nA, nB, nX, rX), |rA1-rA2| <= 0.03 and |rB1-rB2| <= 0.03, opposite labels
print("\n--- Near-exact opposite-label pairs (same charges & X, |drA|<=0.03, |drB|<=0.03, not exact dup) ---")
near_pairs = []
pos_df = df[df["label"] == 1]
neg_df = df[df["label"] == -1]
for _, p in pos_df.iterrows():
    m = neg_df[
        (neg_df["nA"] == p["nA"]) & (neg_df["nB"] == p["nB"]) & (neg_df["X"] == p["X"]) &
        ((neg_df["rA"] - p["rA"]).abs() <= 0.03) & ((neg_df["rB"] - p["rB"]).abs() <= 0.03)
    ]
    for _, q in m.iterrows():
        if p["rA"] == q["rA"] and p["rB"] == q["rB"]:
            continue
        near_pairs.append({
            "pos": p["compound"], "neg": q["compound"], "X": p["X"],
            "nA": int(p["nA"]), "nB": int(p["nB"]),
            "rA_pos": p["rA"], "rA_neg": q["rA"], "rB_pos": p["rB"], "rB_neg": q["rB"],
            "chiA_pos": p["chiA"], "chiA_neg": q["chiA"],
            "chiB_pos": p["chiB"], "chiB_neg": q["chiB"],
            "tau_pos": round(p["tau"], 3), "tau_neg": round(q["tau"], 3),
        })
near_df = pd.DataFrame(near_pairs)
print(f"Found {len(near_df)} near-exact opposite-label pairs:")
if len(near_df):
    print(near_df.sort_values(["X", "nA", "pos"]).to_string(index=False))

# 3. Quick check of 4 physics-motivated electronegativity (chi) Track A expressions (Q3 input ceiling)
print("\n--- Q3 Electronegativity (chi) Track A checks (non-tau-class) ---")
chi_exprs = [
    ("tau + (chiB - chiA)/chiX", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB)) + (chiB - chiA)/chiX"),
    ("tau - chiB/chiX (covalency stabilizes B-X!)", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB)) - chiB/chiX"),
    ("tau + chiA/chiX", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB)) + chiA/chiX"),
    ("tau + (chiX - chiB)/chiX", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB)) + (chiX - chiB)/chiX"),
    ("tau - (chiB - chiA)", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB)) - (chiB - chiA)"),
]
for name, expr in chi_exprs:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    c = score.compare(r, ref)
    by = r["loao_by_anion"]
    print(
        f"  {name:<48} C={m.complexity:>2}  full={r['full']:.4f}  cv={r['cv']:.4f}  loao={r['loao']:.4f} "
        f"(I={by['I']['balanced_accuracy']:.3f})  vs_tau: +{c['only_this_right']}/-{c['only_other_right']} p={c['p']:.2f}"
    )
