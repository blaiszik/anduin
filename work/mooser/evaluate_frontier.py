#!/usr/bin/env python3
"""Master evaluation, honest train-only selection, and Q1 tie-counting script.

Reads train-only survivors from:
  - Engine 1: results/templates_stage_2.json
  - Engine 2: results/beam_c5_8.json
  - Engine 3: results/dimensionless_c5_8.json

Does two strictly separated analyses:
  Part A (Honest Selection): Pre-registered top-1 by inner_cv and top-1 by
          train_loao (among inner_cv >= threshold) at each complexity 5..8,
          both unrestricted-finite and dimensionless-finite, scored ONCE on
          frozen score.py protocols.
  Part B (Q1 Uniqueness / Tie Count): Evaluates all distinct train-strong
          survivors (train_acc >= 0.875) across all engines to compute an exact
          lower bound on distinct tau-class descriptors tied with tau (McNemar
          p >= 0.05) at each complexity 5..8, deduplicated by exact 576-compound
          binary labelings (full_pred_bits and cv_maj_bits), and stratified by
          finite-everywhere vs domain-gated and dimensionless vs unit-dependent.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from common import (
    load_train_and_all,
    verify_and_score_full,
    save_json,
)
import score

RESULTS_DIR = Path(__file__).resolve().parent / "cache"


def check_scale_invariant(expr: str, cols: dict) -> bool:
    """True iff expression is invariant under (rA, rB, rX) -> (s*rA, s*rB, s*rX) up to a constant factor or shift?
    Wait: a tolerance factor is unit-independent (dimensionless) if rescaling radii
    leaves its ORDERING identical (strictly monotone)! Specifically:
      - strict_invariant: f(s*r) == f(r) (pure dimensionless)
      - scale_covariant:  f(s*r) == c(s) * f(r) (homogeneous, e.g. rA - rB; threshold rescales with unit!)
    Here we test strict_invariant (purely dimensionless, like tau and t).
    """
    tree, _, _ = score.parse_expression(expr)
    v1 = score.evaluate(tree, cols)
    scaled = dict(cols)
    for k in ("rA", "rB", "rX"):
        scaled[k] = cols[k] * 1.7320508
    v2 = score.evaluate(tree, scaled)
    fin1 = np.isfinite(v1)
    fin2 = np.isfinite(v2)
    if not np.array_equal(fin1, fin2):
        return False
    if not np.any(fin1):
        return False
    diff = float(np.max(np.abs(v1[fin1] - v2[fin2])))
    scale = 1.0 + float(np.max(np.abs(v1[fin1])))
    return diff <= 1e-7 * scale


def check_order_invariant_under_unit_rescale(expr: str, cols: dict) -> bool:
    """True iff rescaling radii by s>0 preserves exact ordering of all compounds
    (so threshold rescales linearly/monotonically, e.g. homogeneous functions)."""
    tree, _, _ = score.parse_expression(expr)
    v1 = score.evaluate(tree, cols)
    scaled = dict(cols)
    for k in ("rA", "rB", "rX"):
        scaled[k] = cols[k] * 1.7320508
    v2 = score.evaluate(tree, scaled)
    fin1 = np.isfinite(v1)
    fin2 = np.isfinite(v2)
    if not np.array_equal(fin1, fin2):
        return False
    # Check if rank order on finite entries matches (Spearman ~ 1.0 or exact argsort)
    idx1 = np.argsort(v1[fin1])
    v2_ord = v2[fin1][idx1]
    # Monotone non-decreasing or non-increasing
    inc = np.all(v2_ord[1:] >= v2_ord[:-1] - 1e-9)
    dec = np.all(v2_ord[1:] <= v2_ord[:-1] + 1e-9)
    return bool(inc or dec)


def main():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()

    # Reference tau
    tau_model = score.load_entry(score.ROOT / "entries" / "bartel_tau")[1]
    tau_res = score.run_protocols(tau_model, cols)
    tau_full_bits = None
    tau_pred = tau_model.predict((tau_res["threshold"], tau_res["side"]), cols)
    from common import pack_bits
    tau_full_bits = pack_bits(tau_pred == 1)
    tau_cv_bits = pack_bits(np.where(tau_res["cv_rate"] >= 0.5, cols["label"], -cols["label"]) == 1)
    print(f"Reference bartel_tau: full={tau_res['full']:.4f} split={tau_res['split']:.4f} "
          f"cv={tau_res['cv']:.4f} ({tau_res['cv_lo']:.3f}-{tau_res['cv_hi']:.3f}) loao={tau_res['loao']:.4f}")

    # Load all engine outputs
    engine_files = [
        ("templates_s2", RESULTS_DIR / "templates_stage_2.json"),
        ("beam", RESULTS_DIR / "beam_c5_8.json"),
        ("dimensionless", RESULTS_DIR / "dimensionless_c5_8.json"),
    ]
    total_evals_by_c = {5: 0, 6: 0, 7: 0, 8: 0}
    engine_meta = {}
    # Merge survivors by complexity, keeping best train metadata and provenance
    pool_by_c: dict[int, dict[str, dict]] = {5: {}, 6: {}, 7: {}, 8: {}}

    for ename, path in engine_files:
        if not path.exists():
            print(f"WARNING: missing {path}")
            continue
        data = json.loads(path.read_text())
        ne = data["n_evaluated_by_c"]
        engine_meta[ename] = {
            "elapsed_sec": data.get("elapsed_sec"),
            "n_evaluated_by_c": {str(c): int(ne.get(str(c), ne.get(c, 0))) for c in (5, 6, 7, 8)},
        }
        for c in (5, 6, 7, 8):
            total_evals_by_c[c] += int(ne.get(str(c), ne.get(c, 0)))
            for row in data["survivors_by_c"].get(str(c), []):
                expr = row["expression"]
                if expr not in pool_by_c[c]:
                    r = dict(row)
                    r["engines"] = [ename]
                    pool_by_c[c][expr] = r
                else:
                    if ename not in pool_by_c[c][expr]["engines"]:
                        pool_by_c[c][expr]["engines"].append(ename)

    print(f"\nTotal evaluations across loaded engines: {total_evals_by_c} (sum={sum(total_evals_by_c.values()):,})")

    # Annotate unsupervised properties (n_not_finite, scale_invariant, order_unit_invariant, uses_charges)
    # These depend ONLY on X (never labels).
    annotated_by_c: dict[int, list[dict]] = {5: [], 6: [], 7: [], 8: []}
    for c in (5, 6, 7, 8):
        for expr, row in pool_by_c[c].items():
            try:
                tree, real_cx, names = score.parse_expression(expr)
            except score.ExpressionError:
                continue
            if real_cx != c or not (names <= set(score.TAU_INPUTS)):
                continue
            v_all = score.evaluate(tree, cols)
            n_nan = int(np.isnan(v_all).sum())
            uses_charges = bool(names & {"nA", "nB", "nX"})
            dimless = check_scale_invariant(expr, cols)
            unit_ord = True if dimless else check_order_invariant_under_unit_rescale(expr, cols)
            r = dict(row)
            r["n_not_finite_all"] = n_nan
            r["uses_charges"] = uses_charges
            r["dimensionless"] = dimless
            r["unit_order_invariant"] = unit_ord
            r["names"] = sorted(names)
            annotated_by_c[c].append(r)

    # =========================================================================
    # PART A: STRICTLY PRE-REGISTERED TRAIN-ONLY SELECTIONS (NO PEEKING!)
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART A: HONEST PRE-REGISTERED TRAIN-ONLY SELECTIONS (scored once with frozen score.py)")
    print("=" * 90)

    prereg_results = {}
    for c in (5, 6, 7, 8):
        rows = annotated_by_c[c]
        finite_rows = [r for r in rows if r["n_not_finite_all"] == 0]
        dimless_rows = [r for r in finite_rows if r["dimensionless"]]
        icv_floor = 0.870 if c == 5 else 0.880

        picks = {}
        if finite_rows:
            picks["unrestricted_best_icv"] = max(finite_rows, key=lambda r: (r["inner_cv"], r["train_acc"], r["train_loao"]))
            elig = [r for r in finite_rows if r["inner_cv"] >= icv_floor] or finite_rows
            picks["unrestricted_best_trloao"] = max(elig, key=lambda r: (r["train_loao"], r["inner_cv"], r["train_acc"]))
        if dimless_rows:
            picks["dimless_best_icv"] = max(dimless_rows, key=lambda r: (r["inner_cv"], r["train_acc"], r["train_loao"]))
            elig_d = [r for r in dimless_rows if r["inner_cv"] >= icv_floor] or dimless_rows
            picks["dimless_best_trloao"] = max(elig_d, key=lambda r: (r["train_loao"], r["inner_cv"], r["train_acc"]))

        prereg_results[str(c)] = {}
        print(f"\n--- Complexity {c} (N_eval={total_evals_by_c[c]:,}) ---")
        for tag, r in picks.items():
            ev = verify_and_score_full(r["expression"], cols, tau_res)
            ev["train_acc"] = r["train_acc"]
            ev["inner_cv"] = r["inner_cv"]
            ev["train_loao"] = r["train_loao"]
            ev["dimensionless"] = r["dimensionless"]
            ev["unit_order_invariant"] = r["unit_order_invariant"]
            ev["uses_charges"] = r["uses_charges"]
            ev["engines"] = r["engines"]
            prereg_results[str(c)][tag] = ev
            vs = ev["vs_tau"]
            print(
                f"  [{tag:25s}] tr={r['train_acc']:.4f} icv={r['inner_cv']:.4f} tr_loao={r['train_loao']:.4f} "
                f"-> full={ev['full']:.4f} split={ev['split']:.4f} cv={ev['cv']:.4f} ({ev['cv_lo']:.3f}-{ev['cv_hi']:.3f}) "
                f"loao={ev['loao']:.4f} vs_tau=+{vs['only_this_right']}/-{vs['only_other_right']} p={vs['p']:.3f} "
                f"[dimless={r['dimensionless']}, chg={r['uses_charges']}]\n"
                f"      expr: {ev['expression']}"
            )
            an_str = " ".join(f"{a}={ev['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
            print(f"      anions: {an_str}")

    # =========================================================================
    # PART B: Q1 UNIQUENESS / TIE-SET MAP ACROSS ALL TRAIN-STRONG SURVIVORS
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART B: Q1 TIE-SET & FRONTIER MAP (evaluating distinct train survivors)")
    print("=" * 90)

    all_evaluated: dict[int, list[dict]] = {5: [], 6: [], 7: [], 8: []}
    tie_summary = {}

    for c in (5, 6, 7, 8):
        # Deduplicate by train_pred_bits first, keeping best representative per train behavior
        # (prefer dimensionless, then finite, then higher inner_cv)
        rows = sorted(
            annotated_by_c[c],
            key=lambda r: (
                0 if (r["n_not_finite_all"] == 0 and r["dimensionless"]) else (1 if r["n_not_finite_all"] == 0 else 2),
                -r["inner_cv"],
                -r["train_loao"],
                r["expression"],
            ),
        )
        # Evaluate up to 220 distinct survivors per complexity (all finite + top others)
        seen_tr_bits = set()
        to_eval = []
        for r in rows:
            # Always evaluate dimensionless and high-scoring finite rows
            key = (r["train_pred_bits"], r["dimensionless"])
            if key in seen_tr_bits:
                continue
            seen_tr_bits.add(key)
            to_eval.append(r)
            if len(to_eval) >= 240:
                break

        evals = []
        for r in to_eval:
            ev = verify_and_score_full(r["expression"], cols, tau_res)
            if ev is None:
                continue
            ev["train_acc"] = r["train_acc"]
            ev["inner_cv"] = r["inner_cv"]
            ev["train_loao"] = r["train_loao"]
            ev["dimensionless"] = r["dimensionless"]
            ev["unit_order_invariant"] = r["unit_order_invariant"]
            ev["uses_charges"] = r["uses_charges"]
            ev["engines"] = r["engines"]
            ev["is_tau_identical_full"] = (ev["full_pred_bits"] == tau_full_bits)
            ev["is_tau_identical_cv"] = (ev["cv_maj_bits"] == tau_cv_bits)
            evals.append(ev)

        all_evaluated[c] = evals

        # Count distinct ties with tau per PROBLEM.md:
        # "Tied with tau means tau-class and the paired comparison cannot separate them (p >= 0.05).
        #  Two formulas that give every compound the same label are one descriptor, not two."
        ties_all = [e for e in evals if e["vs_tau"]["p"] >= 0.05]
        ties_fin = [e for e in ties_all if e["n_not_finite"] == 0]
        ties_dim = [e for e in ties_fin if e["dimensionless"]]
        ties_no_chg = [e for e in ties_fin if not e["uses_charges"]]

        # Deduplicate by full_pred_bits AND by cv_maj_bits (excluding exact tau identity if any)
        def dedup_bits(lst, field):
            seen = {}
            for e in sorted(lst, key=lambda x: (-x["loao"], -x["cv"], x["expression"])):
                b = e[field]
                if b not in seen:
                    seen[b] = e
            return list(seen.values())

        u_ties_full = dedup_bits(ties_all, "full_pred_bits")
        u_ties_cv = dedup_bits(ties_all, "cv_maj_bits")
        u_ties_fin_full = dedup_bits(ties_fin, "full_pred_bits")
        u_ties_dim_full = dedup_bits(ties_dim, "full_pred_bits")
        u_ties_nochg_full = dedup_bits(ties_no_chg, "full_pred_bits")

        # Count "better than tau" per PROBLEM.md: loao > 0.8317 and paired test does not favor tau at p < 0.05
        better_fin = [
            e for e in u_ties_fin_full
            if e["loao"] > tau_res["loao"]
            and not (e["vs_tau"]["p"] < 0.05 and e["vs_tau"]["only_other_right"] > e["vs_tau"]["only_this_right"])
        ]
        better_dim = [e for e in better_fin if e["dimensionless"]]

        tie_summary[str(c)] = {
            "n_evaluated_search": total_evals_by_c[c],
            "n_scored_protocols": len(evals),
            "distinct_ties_all_fullbits": len(u_ties_full),
            "distinct_ties_all_cvbits": len(u_ties_cv),
            "distinct_ties_finite_fullbits": len(u_ties_fin_full),
            "distinct_ties_dimensionless_fullbits": len(u_ties_dim_full),
            "distinct_ties_radii_only_finite_fullbits": len(u_ties_nochg_full),
            "distinct_better_loao_finite": len(better_fin),
            "distinct_better_loao_dimensionless": len(better_dim),
            "best_cv_finite": max(evals, key=lambda x: (x["n_not_finite"] == 0, x["cv"])) if evals else None,
            "best_loao_among_ties_finite": max(u_ties_fin_full, key=lambda x: (x["loao"], x["cv"])) if u_ties_fin_full else None,
            "best_loao_among_ties_dimless": max(u_ties_dim_full, key=lambda x: (x["loao"], x["cv"])) if u_ties_dim_full else None,
        }

        print(f"\nComplexity {c} (scored {len(evals)} distinct train survivors from {total_evals_by_c[c]:,} search evals):")
        print(f"  Distinct ties with tau (p>=0.05): all={len(u_ties_full)} (cv_bits={len(u_ties_cv)}), "
              f"finite={len(u_ties_fin_full)}, dimensionless={len(u_ties_dim_full)}, radii-only={len(u_ties_nochg_full)}")
        print(f"  Distinct finite ties with LOAO > 0.8317: total={len(better_fin)}, dimensionless={len(better_dim)}")
        if u_ties_fin_full:
            print("  Top 5 distinct finite ties (by LOAO):")
            for e in sorted(u_ties_fin_full, key=lambda x: (-x["loao"], -x["cv"]))[:5]:
                vs = e["vs_tau"]
                print(
                    f"    cv={e['cv']:.4f} loao={e['loao']:.4f} split={e['split']:.4f} full={e['full']:.4f} "
                    f"vs=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.2f}) "
                    f"[dim={e['dimensionless']}, chg={e['uses_charges']}]  {e['expression']}"
                )
        if u_ties_dim_full:
            print("  Top 5 distinct DIMENSIONLESS ties (by LOAO):")
            for e in sorted(u_ties_dim_full, key=lambda x: (-x["loao"], -x["cv"]))[:5]:
                vs = e["vs_tau"]
                print(
                    f"    cv={e['cv']:.4f} loao={e['loao']:.4f} split={e['split']:.4f} full={e['full']:.4f} "
                    f"vs=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.2f}) "
                    f"[chg={e['uses_charges']}]  {e['expression']}"
                )

    # Global distinct tie count across c=5..8 combined
    all_ties_58 = [e for c in (5, 6, 7, 8) for e in all_evaluated[c] if e["vs_tau"]["p"] >= 0.05]
    all_ties_58_fin = [e for e in all_ties_58 if e["n_not_finite"] == 0]
    all_ties_58_dim = [e for e in all_ties_58_fin if e["dimensionless"]]

    uniq_all_full = {e["full_pred_bits"] for e in all_ties_58}
    uniq_all_cv = {e["cv_maj_bits"] for e in all_ties_58}
    uniq_fin_full = {e["full_pred_bits"] for e in all_ties_58_fin}
    uniq_dim_full = {e["full_pred_bits"] for e in all_ties_58_dim}

    print("\n" + "=" * 90)
    print(f"GLOBAL DISTINCT TIES ACROSS COMPLEXITY 5..8 (lower bound from our search):")
    print(f"  All (incl. NaN-gated): {len(uniq_all_full)} distinct full_pred_bits / {len(uniq_all_cv)} cv_maj_bits")
    print(f"  Finite-everywhere:     {len(uniq_fin_full)} distinct full_pred_bits")
    print(f"  Strictly dimensionless:{len(uniq_dim_full)} distinct full_pred_bits")
    print("=" * 90)

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "engines": engine_meta,
        "total_evals_by_c": total_evals_by_c,
        "preregistered_train_only": prereg_results,
        "tie_summary_by_c": tie_summary,
        "global_distinct_ties_c5_8": {
            "all_full_pred_bits": len(uniq_all_full),
            "all_cv_maj_bits": len(uniq_all_cv),
            "finite_full_pred_bits": len(uniq_fin_full),
            "dimensionless_full_pred_bits": len(uniq_dim_full),
        },
        "evaluated_by_c": {str(c): all_evaluated[c] for c in (5, 6, 7, 8)},
    }
    save_json(RESULTS_DIR / "frontier_summary_c5_8.json", out)
    print(f"Saved full frontier summary to {RESULTS_DIR / 'frontier_summary_c5_8.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
