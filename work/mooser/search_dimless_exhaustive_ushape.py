#!/usr/bin/env python3
"""Engine 5 (Round 2): Exhaustive dimensionless U(rA, rB) (c<=4) + octahedral/charge skeletons (c<=8).

Directly tests Wells's Round 1/2 question and Round 2 frontier target:
  Can ANY strictly dimensionless (scale-invariant under r -> 100*r), finite-everywhere,
  complexity <= 8 tau-class formula simultaneously achieve:
    - CV indistinguishable from tau (~0.91+), AND
    - LOAO >= 0.87 with BOTH fluorides (F > 0.80) AND iodides (I > 0.80) strong?

Method:
  1. Exhaustively enumerate ALL dimensionally-typed, finite-everywhere functions of
     (rA, rB) up to complexity 4 (with dim in {-1, 0, +1}, ops {+ - * / **},
     funcs {log, exp, sqrt, abs}, integers 1..6, 0-cost unary minus), deduplicated
     unsupervised on X.
  2. Exhaustively combine every c<=4 dimensionless U(rA, rB) (plus c<=3 dimensionless
     3-radius terms) with all compact dimensionless octahedral & charge skeletons
     A +/- B*(C +/- U) and A +/- (C +/- U)/B up to exact AST complexity 8.
  3. Score strictly on train=460 (direct train_acc + train-internal LOAO mean & min-anion).
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np

from common import (
    load_train_and_all,
    fast_stump_acc_batch,
    make_inner_cv_folds,
    eval_train_inner_metrics,
    canon_subexpr_key,
    verify_and_score_full,
    save_json,
)
import score

OUT_DIR = Path(__file__).resolve().parent / "cache"


def enumerate_dimless_2var(tr_cols: dict, max_c: int = 4):
    """Exact exhaustive enumeration of dimensionally-typed finite functions of (rA, rB) up to max_c."""
    n_tr = tr_cols["n"]
    probe = np.linspace(0, n_tr - 1, 16, dtype=int)
    seen = {}
    levels: dict[int, dict[int, list[tuple[str, np.ndarray]]]] = {
        c: {-1: [], 0: [], 1: []} for c in range(max_c + 1)
    }

    for name in ("rA", "rB"):
        v = tr_cols[name].astype(float)
        k = canon_subexpr_key(v, probe)
        seen[(1, k)] = (0, name)
        levels[0][1].append((name, v))

    consts = [(str(k), np.full(n_tr, float(k))) for k in range(1, 7)]

    def try_add(c: int, d: int, expr: str, v: np.ndarray):
        if not np.all(np.isfinite(v)):
            return
        if float(np.max(np.abs(v))) > 1e8:
            return
        k = canon_subexpr_key(v, probe)
        if k is None or (d, k) in seen:
            return
        seen[(d, k)] = (c, expr)
        levels[c][d].append((expr, v))

    with np.errstate(all="ignore"):
        for c in range(1, max_c + 1):
            # Unary funcs on dim=0
            for ea, va in levels[c - 1][0]:
                if float(va.min()) > 0.0:
                    try_add(c, 0, f"log({ea})", np.log(va))
                    try_add(c, 0, f"sqrt({ea})", np.sqrt(va))
                elif float(va.max()) < 0.0:
                    try_add(c, 0, f"log(-({ea}))", np.log(-va))
                    try_add(c, 0, f"sqrt(-({ea}))", np.sqrt(-va))
                try_add(c, 0, f"exp({ea})", np.exp(va))
                try_add(c, 0, f"exp(-({ea}))", np.exp(-va))
                if float(va.min()) < 0.0 < float(va.max()):
                    try_add(c, 0, f"abs({ea})", np.abs(va))
            for d in (-1, 1):
                for ea, va in levels[c - 1][d]:
                    if float(va.min()) < 0.0 < float(va.max()):
                        try_add(c, d, f"abs({ea})", np.abs(va))

            # Binary ops on ca + cb = c - 1
            for ca in range(c):
                cb = c - 1 - ca
                if ca > cb:
                    continue
                for da in (-1, 0, 1):
                    la = levels[ca][da]
                    if not la:
                        continue
                    for db in (-1, 0, 1):
                        lb = levels[cb][db]
                        if not lb:
                            continue
                        if ca == cb and da > db:
                            continue
                        same = (ca == cb and da == db)
                        can_add = (da == db)
                        d_mul = da + db
                        can_mul = (-1 <= d_mul <= 1)
                        d_dab = da - db
                        can_dab = (-1 <= d_dab <= 1)
                        d_dba = db - da
                        can_dba = (-1 <= d_dba <= 1) and not same
                        can_pow = (da == 0 and db == 0)
                        for i, (ea, va) in enumerate(la):
                            j0 = i if same else 0
                            for j in range(j0, len(lb)):
                                eb, vb = lb[j]
                                if can_add:
                                    try_add(c, da, f"({ea}+{eb})", va + vb)
                                    try_add(c, da, f"({ea}-{eb})", va - vb)
                                if can_mul:
                                    try_add(c, d_mul, f"({ea}*{eb})", va * vb)
                                if can_dab:
                                    try_add(c, d_dab, f"({ea}/{eb})", va / vb)
                                if can_dba and (not same or i != j):
                                    try_add(c, d_dba, f"({eb}/{ea})", vb / va)
                                if can_pow:
                                    if float(va.min()) > 0.0:
                                        try_add(c, 0, f"({ea}**{eb})", np.power(va, vb))
                                        try_add(c, 0, f"({ea}**(-{eb}))", np.power(va, -vb))
                                    if (not same or i != j) and float(vb.min()) > 0.0:
                                        try_add(c, 0, f"({eb}**{ea})", np.power(vb, va))
                                        try_add(c, 0, f"({eb}**(-{ea}))", np.power(vb, -va))

            # Binary ops with integer constants 1..6 (complexity c = (c-2) + 1 + 1)
            if c >= 2:
                for ea, va in levels[c - 2][0]:
                    for cs, cv in consts:
                        try_add(c, 0, f"({ea}+{cs})", va + cv)
                        try_add(c, 0, f"({ea}-{cs})", va - cv)
                        if cs != "1":
                            try_add(c, 0, f"({ea}*{cs})", va * cv)
                            try_add(c, 0, f"({ea}/{cs})", va / cv)
                            if int(cs) <= 3:
                                try_add(c, 0, f"({ea}**{cs})", np.power(va, cv))
                                try_add(c, 0, f"({ea}**(-{cs}))", np.power(va, -cv))
                        try_add(c, 0, f"({cs}/{ea})", cv / va)
                for d in (-1, 1):
                    for ea, va in levels[c - 2][d]:
                        for cs, cv in consts[:4]:
                            if cs != "1":
                                try_add(c, d, f"({ea}*{cs})", va * cv)
                                try_add(c, d, f"({ea}/{cs})", va / cv)
                            try_add(c, -d, f"({cs}/{ea})", cv / va)

    # Collect all dim=0 expressions with exact AST complexity <= max_c
    u_list = []
    for c in range(1, max_c + 1):
        for expr, v in levels[c][0]:
            u_list.append((expr, c, v))
    return u_list, {c: len(levels[c][0]) for c in range(1, max_c + 1)}


def run():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    n_tr = tr_cols["n"]
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)

    # 1. Exact exhaustive dimensionless U(rA, rB) up to c=4!
    U_list, u_counts = enumerate_dimless_2var(tr_cols, max_c=4)
    print(f"Exhaustive dimless U(rA, rB) c=1..4 built in {time.time()-t0:.2f}s: {u_counts} (total={len(U_list)})")

    # Verify (rA/rB)/log(rA/rB) is in U_list (or its exact equivalent)
    # Build also compact 3-radius dimensionless shapes (cx <= 3) to test alongside U(rA, rB)
    extra_u_exprs = [
        "rX/rB", "rB/rX", "rA/rX", "rX/rA",
        "(rA+rX)/rB", "(rB+rX)/rA", "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)",
        "rX/(rA-rB)", "rA/(rB+rX)", "rX/(rB+rX)", "rB/(rB+rX)", "(rA-rB)/rX", "(rX-rB)/rA",
    ]
    for e in extra_u_exprs:
        tree, cx, _ = score.parse_expression(e)
        v = score.evaluate(tree, tr_cols)
        if np.all(np.isfinite(v)):
            U_list.append((e, cx, v))

    # Build exact dimensionless octahedral & charge skeletons (A, B, C)
    # Every skeleton (A, B, C) has known complexity; total complexity must be in {5, 6, 7, 8}
    def make_pool(exprs):
        out = []
        for e in exprs:
            tree, cx, _ = score.parse_expression(e)
            v = score.evaluate(tree, tr_cols)
            if np.all(np.isfinite(v)):
                out.append((e, cx, v))
        return out

    A_pool = make_pool([
        "rX/rB", "rB/rX", "(rA+rX)/rB", "(rB+rX)/rA", "(rA+rX)/(rB+rX)",
        "rX/(rB+rX)", "rB/(rB+rX)", "rA/(rB+rX)", "rA/rX", "rX/rA",
        "log(rX/rB)", "sqrt(rX/rB)", "(rX/rB)**2", "(rX-rB)/rB",
        "rX/rB + rB/rX", "rX/rB + nX*(rB/rX)", "rX/rB + nA*(rB/rX)",
        "rX/rB - nA*(rB/rX)", "rX/rB + (rB/rX)**2",
        "nA", "nB", "-nX", "nA/(-nX)", "nB/(-nX)", "nA/nB",
    ])
    B_pool = [("1", -1, None)] + make_pool([
        "nA", "nB", "-nX", "nA/nB", "nB/nA", "nA/(-nX)", "nB/(-nX)",
        "rB/rX", "rX/rB", "rA/rX", "rX/rA", "rA/rB", "rB/rA",
        "sqrt(nA)", "log(nA)", "nA**2", "2", "3",
    ])
    C_pool = [("0", -1, None)] + make_pool([
        "nA", "nB", "-nX", "nA/(-nX)", "nB/(-nX)", "nA/nB", "nB/nA",
        "1", "2", "3", "4", "rX/rB", "rB/rX", "rA/rX", "rX/rA",
    ])

    print(f"Skeletons: |A|={len(A_pool)}, |B|={len(B_pool)}, |C|={len(C_pool)}, |U|={len(U_list)}")

    # Split U_list by complexity for clean streaming
    U_by_c: dict[int, list[tuple[str, int, np.ndarray]]] = {1: [], 2: [], 3: [], 4: []}
    for ue, uc, uv in U_list:
        if uc in U_by_c:
            U_by_c[uc].append((ue, uc, uv))

    # PASS 1: EXACT Bartel-skeleton & nA/nB/nX-charge skeletons across 100% of U(rA, rB) c=1..4!
    # Specifically: ALL (A, B, C) with c(A) + c(B) + c(C) <= 2 (includes A=rX/rB, B=nA, C=nA!) x ALL U(c<=4)
    # Plus wider (A, B, C) x U(c<=3)
    CUTOFF = 0.890
    top_by_c: dict[int, dict[str, float]] = {5: {}, 6: {}, 7: {}, 8: {}}
    counts_by_c = {5: 0, 6: 0, 7: 0, 8: 0}

    buf_e, buf_c, buf_v = [], [], []
    BATCH = 4096

    def flush():
        nonlocal buf_e, buf_c, buf_v
        if not buf_e:
            return
        V = np.vstack(buf_v)
        accs = fast_stump_acc_batch(V, y_tr)
        for e, cx, acc in zip(buf_e, buf_c, accs):
            counts_by_c[cx] += 1
            if acc >= CUTOFF:
                prev = top_by_c[cx].get(e)
                if prev is None or acc > prev:
                    top_by_c[cx][e] = float(acc)
        buf_e, buf_c, buf_v = [], [], []

    def push(cx: int, e: str, v: np.ndarray):
        if cx < 5 or cx > 8:
            return
        if not np.all(np.isfinite(v)):
            return
        buf_e.append(e)
        buf_c.append(cx)
        buf_v.append(v)
        if len(buf_e) >= BATCH:
            flush()

    with np.errstate(all="ignore"):
        # Sub-pass 1A: Exact Bartel/charge skeletons (A in cx<=1 or octahedral U, B in {nA, nB, -nX, rB/rX}, C in {nA, nB, -nX}) x ALL U (c=1..4)!
        A_core = [x for x in A_pool if x[1] <= 1 or x[0] in ("rX/rB + rB/rX", "rX/rB + nX*(rB/rX)", "(rA+rX)/rB")]
        B_core = [x for x in B_pool if x[1] <= 0 or x[0] in ("rB/rX", "nA/(-nX)", "nB/(-nX)", "nA/nB")]
        C_core = [x for x in C_pool if x[1] <= 0]  # '0', nA, nB, -nX
        print(f"Sub-pass 1A: |A_core|={len(A_core)} x |B_core|={len(B_core)} x |C_core|={len(C_core)} x ALL |U|={len(U_list)}...")
        for ae, ac, av in A_core:
            for be, bc, bv in B_core:
                for ce, cc, cv in C_core:
                    # Max u complexity allowed so total <= 8:
                    # Case B=='1', C=='0': cx = ac + uc + 1
                    # Case B=='1', C!='0': cx = ac + cc + uc + 2
                    # Case B!='1', C=='0': cx = ac + bc + uc + 2
                    # Case B!='1', C!='0': cx = ac + bc + cc + uc + 3
                    base_ops = 1 + (0 if bc < 0 else bc + 1) + (0 if cc < 0 else cc + 1)
                    max_uc = 8 - ac - base_ops
                    if max_uc < 1:
                        continue
                    for uc in range(1, min(4, max_uc) + 1):
                        cx = ac + base_ops + uc
                        if cx < 5 or cx > 8:
                            continue
                        for ue, _, uv in U_by_c[uc]:
                            if bc < 0 and cc < 0:
                                push(cx, f"({ae}+({ue}))", av + uv)
                                push(cx, f"({ae}-({ue}))", av - uv)
                            elif bc < 0 and cc >= 0:
                                # A +/- (C +/- U) -> redundant with A+C +/- U unless C=0; skip C+U dupes except C-U
                                push(cx, f"({ae}+({ce}-({ue})))", av + (cv - uv))
                                push(cx, f"({ae}-({ce}-({ue})))", av - (cv - uv))
                            elif bc >= 0 and cc < 0:
                                bm = bv * uv
                                bd = uv / bv
                                push(cx, f"({ae}+({be}*({ue})))", av + bm)
                                push(cx, f"({ae}-({be}*({ue})))", av - bm)
                                push(cx, f"({ae}+( ({ue})/{be} ))", av + bd)
                                push(cx, f"({ae}-( ({ue})/{be} ))", av - bd)
                            else:
                                # A +/- B*(C +/- U) and A +/- (C +/- U)/B (Bartel tau is A - B*(C - U)!)
                                cmu = cv - uv
                                cpu = cv + uv
                                push(cx, f"({ae}-({be}*({ce}-({ue}))))", av - bv * cmu)
                                push(cx, f"({ae}+({be}*({ce}-({ue}))))", av + bv * cmu)
                                push(cx, f"({ae}-({be}*({ce}+({ue}))))", av - bv * cpu)
                                push(cx, f"({ae}+({be}*({ce}+({ue}))))", av + bv * cpu)
                                push(cx, f"({ae}-( ({ce}-({ue}))/{be} ))", av - cmu / bv)
                                push(cx, f"({ae}+( ({ce}-({ue}))/{be} ))", av + cmu / bv)
        flush()
        print(f"  Done Sub-pass 1A in {time.time()-t0:.1f}s: counts={counts_by_c}, hits(>={CUTOFF})="
              f"{ {c: len(d) for c, d in top_by_c.items()} }")

        # Sub-pass 1B: Full A_pool x B_pool x C_pool x U(c<=3) (captures richer octahedral/charge combos!)
        print("Sub-pass 1B: Full A x B x C x U(c<=3)...")
        for ae, ac, av in A_pool:
            for be, bc, bv in B_pool:
                for ce, cc, cv in C_pool:
                    base_ops = 1 + (0 if bc < 0 else bc + 1) + (0 if cc < 0 else cc + 1)
                    max_uc = 8 - ac - base_ops
                    if max_uc < 1:
                        continue
                    for uc in range(1, min(3, max_uc) + 1):
                        cx = ac + base_ops + uc
                        if cx < 5 or cx > 8:
                            continue
                        for ue, _, uv in U_by_c[uc]:
                            if bc < 0 and cc < 0:
                                push(cx, f"({ae}+({ue}))", av + uv)
                                push(cx, f"({ae}-({ue}))", av - uv)
                            elif bc >= 0 and cc < 0:
                                push(cx, f"({ae}+({be}*({ue})))", av + bv * uv)
                                push(cx, f"({ae}-({be}*({ue})))", av - bv * uv)
                                push(cx, f"({ae}+( ({ue})/{be} ))", av + uv / bv)
                                push(cx, f"({ae}-( ({ue})/{be} ))", av - uv / bv)
                            elif bc >= 0 and cc >= 0:
                                cmu = cv - uv
                                push(cx, f"({ae}-({be}*({ce}-({ue}))))", av - bv * cmu)
                                push(cx, f"({ae}+({be}*({ce}-({ue}))))", av + bv * cmu)
                                push(cx, f"({ae}-( ({ce}-({ue}))/{be} ))", av - cmu / bv)
                                push(cx, f"({ae}+( ({ce}-({ue}))/{be} ))", av + cmu / bv)
        flush()
        print(f"  Done Sub-pass 1B in {time.time()-t0:.1f}s: counts={counts_by_c}, hits(>={CUTOFF})="
              f"{ {c: len(d) for c, d in top_by_c.items()} }")

    # Compute strictly train-only inner_cv, train_loao, train_loao_min on top distinct survivors!
    print("\nEvaluating strictly train-only metrics on top dimensionless U-shape survivors...")
    tr_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in tr_cols.items()}
    tau_res = score.run_protocols(score.load_entry(score.ROOT / "entries" / "bartel_tau")[1], cols)

    summary = {
        "engine": "dimless_exhaustive_ushape_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "u_2var_counts": u_counts,
        "n_evaluated_by_c": counts_by_c,
        "n_evaluated_total": int(sum(counts_by_c.values())),
        "cutoff_train_acc": CUTOFF,
        "survivors_by_c": {},
        "preregistered_scored": {},
    }

    for cx in (5, 6, 7, 8):
        items = sorted(top_by_c[cx].items(), key=lambda kv: (-kv[1], kv[0]))
        distinct = []
        seen_bits = set()
        for expr, _ in items[:2500]:
            try:
                tree, real_cx, names = score.parse_expression(expr)
            except score.ExpressionError:
                continue
            if real_cx != cx or not (names <= set(score.TAU_INPUTS)):
                continue
            v_tr = score.evaluate(tree, tr_cols)
            if not np.all(np.isfinite(v_tr)):
                continue
            v_pm = score.evaluate(tree, tr_pm)
            if not np.all(np.isfinite(v_pm)) or float(np.max(np.abs(v_tr - v_pm))) > 1e-6 * (1.0 + float(np.max(np.abs(v_tr)))):
                continue
            m = eval_train_inner_metrics(v_tr, tr_cols, inner_folds)
            if m["train_pred_bits"] in seen_bits:
                continue
            seen_bits.add(m["train_pred_bits"])
            distinct.append({
                "expression": expr,
                "complexity": real_cx,
                "train_acc": m["train_acc"],
                "inner_cv": m["inner_cv"],
                "train_loao": m["train_loao"],
                "train_loao_min": m["train_loao_min"],
                "train_loao_by_anion": m["train_loao_by_anion"],
                "train_pred_bits": m["train_pred_bits"],
            })
            if len(distinct) >= 250:
                break
        summary["survivors_by_c"][str(cx)] = distinct
        print(f"\nDimless Exhaustive U-shape c={cx}: eval={counts_by_c[cx]:,}, hits(>={CUTOFF})={len(items)}, distinct={len(distinct)}")
        for r in sorted(distinct, key=lambda x: (-x["inner_cv"], -x["train_acc"]))[:5]:
            print(f"  [icv]  tr={r['train_acc']:.4f} icv={r['inner_cv']:.4f} tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")
        for r in sorted(distinct, key=lambda x: (-x["train_loao"], -x["train_loao_min"], -x["inner_cv"]))[:5]:
            print(f"  [loao] tr={r['train_acc']:.4f} icv={r['inner_cv']:.4f} tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")
        for r in sorted(distinct, key=lambda x: (-x["train_loao_min"], -x["train_loao"], -x["inner_cv"]))[:5]:
            print(f"  [minA] tr={r['train_acc']:.4f} icv={r['inner_cv']:.4f} tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")

        # Pre-registered train-only evaluation on frozen score.py for c=6,7,8:
        #   (1) best inner_cv
        #   (2) best train_loao among inner_cv >= 0.895
        #   (3) best train_loao_min among inner_cv >= 0.895 (targets BOTH F and I strong!)
        if distinct and cx >= 6:
            elig = [r for r in distinct if r["inner_cv"] >= 0.895] or distinct
            picks = {
                "best_icv": max(distinct, key=lambda r: (r["inner_cv"], r["train_acc"], r["train_loao"])),
                "best_trloao_highcv": max(elig, key=lambda r: (r["train_loao"], r["train_loao_min"], r["inner_cv"])),
                "best_minanion_highcv": max(elig, key=lambda r: (r["train_loao_min"], r["train_loao"], r["inner_cv"])),
            }
            summary["preregistered_scored"][str(cx)] = {}
            print(f"  --> Frozen score.py on pre-registered train-only picks (c={cx}):")
            for tag, r in picks.items():
                ev = verify_and_score_full(r["expression"], cols, tau_res)
                if ev is None:
                    continue
                summary["preregistered_scored"][str(cx)][tag] = ev
                vs = ev["vs_tau"]
                an = " ".join(f"{a}={ev['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
                print(
                    f"      [{tag:20s}] full={ev['full']:.4f} split={ev['split']:.4f} cv={ev['cv']:.4f} "
                    f"loao={ev['loao']:.4f} vs=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.3f}) "
                    f"| {an}\n        expr: {ev['expression']}"
                )

    save_json(OUT_DIR / "dimless_exhaustive_ushape_c5_8.json", summary)
    print(f"\nSaved to {OUT_DIR / 'dimless_exhaustive_ushape_c5_8.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run()
