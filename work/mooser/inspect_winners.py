#!/usr/bin/env python3
"""Diagnostic & tie-refinement check on Mooser's pre-registered winners and tie set."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from common import load_train_and_all, save_json
import score

RESULTS_DIR = Path(__file__).resolve().parent / "cache"


def main():
    cols, tr_cols, _ = load_train_and_all()
    data = json.loads((RESULTS_DIR / "frontier_summary_c5_8.json").read_text())

    # 1. Exact tie counts under both definitions:
    #    (a) PROBLEM.md: p >= 0.05 (all / finite / dimensionless)
    #    (b) Strict PROSPECTOR.md: p >= 0.05 AND cv >= 0.890 (within tau's 95% CI)
    print("=== TIE COUNTS BY COMPLEXITY (deduplicated by exact 576-compound full_pred_bits) ===")
    global_p05_fin = set()
    global_p05_dim = set()
    global_ci_fin = set()
    global_ci_dim = set()
    for c in ("5", "6", "7", "8"):
        evals = data["evaluated_by_c"][c]
        p05_fin = {e["full_pred_bits"] for e in evals if e["n_not_finite"] == 0 and e["vs_tau"]["p"] >= 0.05}
        p05_dim = {e["full_pred_bits"] for e in evals if e["n_not_finite"] == 0 and e["dimensionless"] and e["vs_tau"]["p"] >= 0.05}
        ci_fin = {e["full_pred_bits"] for e in evals if e["n_not_finite"] == 0 and e["vs_tau"]["p"] >= 0.05 and e["cv"] >= 0.890}
        ci_dim = {e["full_pred_bits"] for e in evals if e["n_not_finite"] == 0 and e["dimensionless"] and e["vs_tau"]["p"] >= 0.05 and e["cv"] >= 0.890}
        global_p05_fin |= p05_fin
        global_p05_dim |= p05_dim
        global_ci_fin |= ci_fin
        global_ci_dim |= ci_dim
        print(f"  c={c}: p>=0.05 (finite={len(p05_fin):3d}, dimless={len(p05_dim):2d}) | "
              f"p>=0.05 & cv>=0.890 (finite={len(ci_fin):3d}, dimless={len(ci_dim):2d})")
    print(f"  TOTAL c=5..8 (unique full_pred_bits): p>=0.05 (finite={len(global_p05_fin)}, dimless={len(global_p05_dim)}) | "
          f"p>=0.05 & cv>=0.890 (finite={len(global_ci_fin)}, dimless={len(global_ci_dim)})")

    # 2. Check cleaned candidate expressions on key diagnostic compounds
    #    (Wells's CsCoCl3/CsZnCl3, the 3 LOAO iodides CsTmI3/CsYbI3/CsDyI3, Zachariasen's 4 A4+/B2+ oxides)
    key_compounds = [
        "CsCoCl3", "CsZnCl3",
        "CsTmI3", "CsYbI3", "CsDyI3", "CsSnI3", "CsPbI3",
        "CeTiO3", "PuVO3", "PuCrO3", "AmVO3",
    ]
    comp_to_idx = {str(c): i for i, c in enumerate(cols["compound"])}

    candidates = [
        ("bartel_tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
        ("mooser_rational_c7", "rX/rB + (rB/rX)*(nX + rB/(rA - rB))"),
        ("mooser_rational_c8", "(rA + rX)/rB + (rB/rX)*(nX + rX/(rA - rB))"),
        ("mooser_rational_c6", "rX/rB - (nA - rX/(rA - rB))/nB"),
        ("mooser_radii_loao_c7", "(exp(rB) - rA + rX**(rB**(-rA)))/sqrt(rX)"),
        ("mooser_radii_cv_c7", "(rB/rA)**rX - (rB + rX**(-rA))**(rB**(-rB))"),
    ]
    tau_res = score.run_protocols(score.TrackA(candidates[0][1]), cols)

    print("\n=== CANDIDATE DIAGNOSTICS & LOAO THRESHOLD STABILITY ===")
    for name, expr in candidates:
        m = score.TrackA(expr)
        res = score.run_protocols(m, cols)
        vs = score.compare(res, tau_res)
        vals = score.evaluate(m.tree, cols)
        # Check LOAO thresholds across the 5 held-out anions
        everyone = np.arange(cols["n"])
        thrs = {}
        for an in score.ANIONS:
            tr_idx = everyone[cols["X"] != an]
            thrs[an] = m.fit(score.take(cols, tr_idx))
        print(f"\n{name} (c={m.complexity}, inputs={m.inputs}, nan={res['n_not_finite']}):")
        print(f"  expr: {m.expression}")
        print(f"  full={res['full']:.4f} split={res['split']:.4f} cv={res['cv']:.4f} ({res['cv_lo']:.3f}-{res['cv_hi']:.3f}) "
              f"loao={res['loao']:.4f} vs_tau=+{vs['only_this_right']}/-{vs['only_other_right']} p={vs['p']:.3f}")
        print(f"  full rule: {res['side']} {res['threshold']:.4f}")
        print("  LOAO thresholds & bal_acc: " + ", ".join(
            f"{a}:{thrs[a][1]}{thrs[a][0]:.3f}({res['loao_by_anion'][a]['balanced_accuracy']:.3f})" for a in score.ANIONS
        ))
        # Check predictions on key compounds (using full threshold and held-out-I threshold for iodides)
        pred_full = m.predict((res["threshold"], res["side"]), cols)
        pred_noI = m.predict(thrs["I"], cols)
        hits = []
        for kc in key_compounds:
            i = comp_to_idx[kc]
            y_true = int(cols["label"][i])
            pf = int(pred_full[i])
            ok_str = "OK" if pf == y_true else "ERR"
            if cols["X"][i] == "I":
                pi = int(pred_noI[i])
                ok_str += f"/noI:{'OK' if pi == y_true else 'ERR'}"
            hits.append(f"{kc}({y_true:+d}):{vals[i]:.3f}[{ok_str}]")
        print("  key compounds: " + " | ".join(hits[:5]))
        print("                 " + " | ".join(hits[5:]))

    # Check if mooser_rational_c7 has a U-shape in rA/rB (Wells's handoff!)
    print("\n=== CHECKING WELLS'S HANDOFF: U-SHAPE IN rA/rB FOR mooser_rational_c7 ===")
    # rX/rB + (rB/rX)*(nX + rB/(rA - rB)) = 1/mu + mu*(nX + 1/(rho - 1))
    # Note: monotonic in rho = rA/rB! NOT U-shaped! Why does it beat tau on iodides?!
    # Because CsCoCl3/CsZnCl3 have rX/rB = 2.45 (larger than CsTmI3/CsYbI3/CsDyI3's rX/rB = 2.0-2.14!)
    for kc in ("CsCoCl3", "CsZnCl3", "CsTmI3", "CsYbI3", "CsDyI3"):
        i = comp_to_idx[kc]
        rho = cols["rA"][i] / cols["rB"][i]
        mu_inv = cols["rX"][i] / cols["rB"][i]
        print(f"  {kc:8s}: label={cols['label'][i]:+d}  rA/rB={rho:.3f}  rX/rB={mu_inv:.3f}  nX={cols['nX'][i]:.0f}")


if __name__ == "__main__":
    main()
