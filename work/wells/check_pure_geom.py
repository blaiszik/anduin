"""Check pure-geometry Pauling form and detailed LOAO/error breakdown of P2 and C1 vs tau."""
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

exprs = [
    ("bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
    ("pauling_rational_tau (P2, C=10)", "rX/rB - nA*(nA - rA/(2*rB) - rA/(rA - rB))"),
    ("rational_ushape_tau (C1, C=8)", "rX/rB - nA*(nA - rA/rB - rB/(rA - rB))"),
    ("pure_geom_rational (C=6, no nA)", "rX/rB + rA/rB + rB/(rA - rB)"),
    ("pure_geom_pauling (C=8, no nA)", "rX/rB + rA/(2*rB) + rA/(rA - rB)"),
]

for name, expr in exprs:
    m = score.TrackA(expr)
    r = score.run_protocols(m, cols)
    c = score.compare(r, ref)
    by = r["loao_by_anion"]
    print(f"\n=== {name} (C={m.complexity}) ===")
    print(f"  expr:  {expr}")
    print(f"  full={r['full']:.4f}  split={r['split']:.4f}  cv={r['cv']:.4f} ({r['cv_lo']:.4f}-{r['cv_hi']:.4f})  loao={r['loao']:.4f}")
    print(f"  full thr: {r['threshold']:.5f} ({r['side']})")
    print(f"  vs tau: +{c['only_this_right']}/-{c['only_other_right']}, McNemar p={c['p']:.3f}")
    everyone = np.arange(cols["n"])
    for anion in score.ANIONS:
        tr, te = everyone[cols["X"] != anion], everyone[cols["X"] == anion]
        st = m.fit(score.take(cols, tr))
        v = by[anion]
        print(f"    LOAO {anion:<2}: thr={st[0]:.5f} ({st[1]})  bal={v['balanced_accuracy']:.4f}  plain={v['accuracy']:.4f}")

# Inspect P2 vs tau disagreements
p2_m = score.TrackA("rX/rB - nA*(nA - rA/(2*rB) - rA/(rA - rB))")
tau_m = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
p2_res = score.run_protocols(p2_m, cols)
df["tau"] = score.evaluate(tau_m.tree, cols)
df["p2"] = score.evaluate(p2_m.tree, cols)
df["tau_ok"] = ref["cv_rate"] >= 0.5
df["p2_ok"] = p2_res["cv_rate"] >= 0.5

print("\n--- P2 RIGHT where tau WRONG ---")
print(df[df["p2_ok"] & ~df["tau_ok"]][["compound", "label", "X", "nA", "nB", "rA", "rB", "rX", "tau", "p2"]].to_string(index=False))

print("\n--- P2 WRONG where tau RIGHT ---")
print(df[~df["p2_ok"] & df["tau_ok"]][["compound", "label", "X", "nA", "nB", "rA", "rB", "rX", "tau", "p2"]].to_string(index=False))

print("\n--- P2 on Iodide perovskites (and nearest non-perovskite iodides) ---")
iod = df[df["X"] == "I"].sort_values("p2").head(12)
print(iod[["compound", "label", "rA", "rB", "rX", "tau", "p2"]].to_string(index=False))
