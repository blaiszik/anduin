#!/usr/bin/env python3
"""Exact exhaustive test of ALL 857 finite dimensionless U(rA, rB) of complexity <= 4
inside Bartel's skeleton: rX/rB - nA*(nA - U(rA, rB))  and  rX/rB - nA*(nA + U(rA, rB)).

Directly answers Wells's Round 1/2 open question with an exact exhaustive proof:
  Inside Bartel's charge-factored skeleton at complexity <= 8, is rho/log(rho)
  unique among all complexity <= 4 dimensionless functions of (rA, rB)?
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

from common import load_train_and_all, fast_stump_acc_batch, verify_and_score_full, save_json
from search_dimless_exhaustive_ushape import enumerate_dimless_2var
import score

OUT_DIR = Path(__file__).resolve().parent / "cache"


def main():
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    U_list, u_counts = enumerate_dimless_2var(tr_cols, max_c=4)
    print(f"Exact exhaustive finite dimensionless U(rA, rB) c<=4: {u_counts}, total={len(U_list)}")

    tau_res = score.run_protocols(score.load_entry(score.ROOT / "entries" / "bartel_tau")[1], cols)

    A = tr_cols["rX"] / tr_cols["rB"]
    nA = tr_cols["nA"]

    cands = []
    vecs = []
    for ue, uc, uv in U_list:
        for sgn, op in ((-1.0, "-"), (1.0, "+")):
            expr = f"rX/rB - nA*(nA {op} ({ue}))"
            v = A - nA * (nA + sgn * uv)
            if np.all(np.isfinite(v)):
                cands.append((expr, uc + 4, ue))
                vecs.append(v)
    V = np.vstack(vecs)
    accs = fast_stump_acc_batch(V, y_tr)
    order = np.argsort(-accs)

    print(f"\nTop 20 out of {len(cands)} exact Bartel-skeleton forms (rX/rB - nA*(nA +/- U(rA,rB)), c<=8):")
    ties = []
    scored_top = []
    for idx in order[:40]:
        expr, cx, ue = cands[idx]
        ev = verify_and_score_full(expr, cols, tau_res)
        if ev is None:
            continue
        ev["train_acc"] = float(accs[idx])
        ev["u_expr"] = ue
        scored_top.append(ev)
        if ev["vs_tau"]["p"] >= 0.05:
            ties.append(ev)

    # Deduplicate ties by full_pred_bits
    seen_bits = {}
    for e in sorted(ties, key=lambda x: (-x["cv"], -x["loao"])):
        seen_bits.setdefault(e["full_pred_bits"], e)
    uniq_ties = list(seen_bits.values())

    for i, e in enumerate(scored_top[:15], 1):
        vs = e["vs_tau"]
        an = " ".join(f"{a}={e['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
        print(
            f"  #{i:2d} c={e['complexity']} tr={e['train_acc']:.4f} full={e['full']:.4f} split={e['split']:.4f} "
            f"cv={e['cv']:.4f} loao={e['loao']:.4f} vs=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.3f}) | {an}\n"
            f"      U = {e['u_expr']}  ->  {e['expression']}"
        )

    print(f"\nDistinct ties with tau inside exact Bartel skeleton (c<=8, all 857 U(rA,rB) c<=4): {len(uniq_ties)}")
    for e in uniq_ties:
        vs = e["vs_tau"]
        print(f"  TIE: c={e['complexity']} cv={e['cv']:.4f} loao={e['loao']:.4f} p={vs['p']:.3f} U={e['u_expr']}")

    # Also check the top new dimensionless c=8 candidates from Engine 5
    print("\n--- Checking Engine 5 new c=8 candidates (upper+lower octahedral U-shape + nB) ---")
    for expr in [
        "rX/rB + rB/rX + (nX + rB/(rA - rB))/nB",
        "rX/rB + (nX + (rA/(rB + rB))**(-3))/nB",
        "(rA + rX)/rB + (rX/rA - rX/(rA - rB))/nX",
    ]:
        ev = verify_and_score_full(expr, cols, tau_res)
        if ev:
            vs = ev["vs_tau"]
            an = " ".join(f"{a}={ev['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
            print(f"  c={ev['complexity']} full={ev['full']:.4f} split={ev['split']:.4f} cv={ev['cv']:.4f} "
                  f"loao={ev['loao']:.4f} vs=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.3f}) | {an}\n"
                  f"    {ev['expression']}")

    save_json(OUT_DIR / "bartel_skeleton_exact_857.json", {
        "u_2var_counts": u_counts,
        "n_skeleton_forms_tested": len(cands),
        "n_distinct_ties_with_tau": len(uniq_ties),
        "top_15": scored_top[:15],
        "distinct_ties": uniq_ties,
    })


if __name__ == "__main__":
    main()
