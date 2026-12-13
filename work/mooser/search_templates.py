#!/usr/bin/env python3
"""Engine 1: Structured compositional template search for complexity 5-8 (tau-class).

Evaluates well-defined algebraic families strictly on the 460 `train` rows:
  - Family T1: Factored 3-piece & 2-piece packing+charge forms
               A op1 (B op2 (C op3 D))  and  A op1 (B op2 D)  and  A op1 D
  - Family T2: Windowed & quadratic packing+charge forms
               A op1 abs(C - D),  A op1 (C - D)**2,  abs(E - k),  (E - k)**2

Every expression uses only {rA, rB, rX, nA, nB, nX}, ops {+ - * / **},
funcs {log, exp, sqrt, abs}, and integers 1..12, with exact AST complexity in {5, 6, 7, 8}.
Selection uses ONLY the 460 train rows; full 576 / test / cv / loao are never touched here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np

from common import (
    load_train_and_all,
    fast_stump_acc_batch,
    make_inner_cv_folds,
    eval_train_inner_metrics,
    canon_subexpr_key,
    save_json,
)
import score

OUT_DIR = Path(__file__).resolve().parent / "cache"


def eval_expr_on(expr: str, cols: dict) -> tuple[int, np.ndarray] | None:
    try:
        tree, cx, names = score.parse_expression(expr)
    except score.ExpressionError:
        return None
    if not (names <= set(score.TAU_INPUTS)):
        return None
    v = score.evaluate(tree, cols)
    return cx, v


def build_pools(tr_cols: dict):
    """Build deterministic, unsupervised subexpression pools with exact AST complexities."""
    probe = np.linspace(0, tr_cols["n"] - 1, 16, dtype=int)

    def dedup_pool(exprs: list[str], max_cx: int) -> list[tuple[str, int, np.ndarray]]:
        seen = {}
        out = []
        for e in exprs:
            res = eval_expr_on(e, tr_cols)
            if res is None:
                continue
            cx, v = res
            if cx > max_cx:
                continue
            if np.isfinite(v).sum() < 400:  # require mostly finite on train (460)
                continue
            # Keep both signs distinct in pool if needed? No, ops handle + and -
            k = canon_subexpr_key(v, probe)
            if k is None:
                continue
            if k not in seen or cx < seen[k][1]:
                seen[k] = (e, cx, v)
        for e, cx, v in seen.values():
            out.append((e, cx, v))
        out.sort(key=lambda x: (x[1], x[0]))
        return out

    # Pool A: primary packing/octahedral/charge terms (complexity 0..3)
    a_exprs = [
        "rA", "rB", "rX", "nA", "nB", "-nX",
        "rX/rB", "rB/rX", "rA/rB", "rB/rA", "rA/rX", "rX/rA",
        "rX-rB", "rA-rB", "rA-rX", "rA+rX", "rB+rX", "rA+rB",
        "rX*rB", "rA*rB", "rA*rX", "nA/nB", "nB/nA", "nA/(-nX)", "nB/(-nX)",
        "log(rX/rB)", "sqrt(rX/rB)", "exp(rX/rB)", "exp(-rB/rX)",
        "log(rA/rB)", "sqrt(rA/rB)", "log(rA/rX)", "sqrt(rA/rX)",
        "(rX/rB)**2", "(rB/rX)**2", "(rA/rB)**2",
        "rX/(rB+rX)", "rB/(rB+rX)", "rA/(rB+rX)", "rA/(rA+rX)", "rX/(rA+rX)",
        "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)", "(rA+rX)/rB", "(rB+rX)/rA",
        "(rX-rB)/rB", "(rA-rB)/rX", "(rA-rB)/rB", "(rX-rB)/rX",
        "rX/(rA-rB)", "rA/(rX-rB)", "rB/(rA-rB)",
        "rX/rB**2", "rX**2/rB", "rA/rB**2", "rX/(rA*rB)", "(rA*rX)/rB",
        "nA*rX/rB", "rX/(rB*nA)", "(-nX)*rX/rB", "rX/(rB*(-nX))", "nB*rX/rB",
        "nA**2", "nB**2", "nA*nB", "nA*(-nX)", "nB*(-nX)",
    ]
    A_pool = dedup_pool(a_exprs, max_cx=3)

    # Pool B: multiplicative weights (including '1' = no multiplier)
    b_exprs = [
        "nA", "nB", "-nX", "rA", "rB", "rX",
        "nA/(-nX)", "nB/(-nX)", "nA/nB", "nB/nA",
        "rA/rB", "rX/rB", "rB/rX", "rA/rX", "rX/rA",
        "sqrt(nA)", "log(nA)", "sqrt(nB)", "log(nB)", "exp(nA)", "exp(-nA)",
        "nA*nB", "nA*(-nX)", "nA**2", "nB**2",
        "nA+nB", "nB-nA",
    ]
    B_pool = [("1", -1, None)] + dedup_pool(b_exprs, max_cx=2)
    # Add integer multipliers 2, 3, 4 (complexity 1)
    for k in (2, 3, 4):
        B_pool.append((str(k), 1, np.full(tr_cols["n"], float(k))))

    # Pool C: inner shift/offset terms (including '0' = no offset)
    c_exprs = [
        "nA", "nB", "-nX", "rA", "rB", "rX",
        "rA/rB", "rB/rA", "rX/rB", "rB/rX", "rA/rX", "rX/rA",
        "nA/(-nX)", "nB/(-nX)", "nA/nB", "nB/nA",
        "sqrt(nA)", "log(nA)", "nA**2", "rA+rX", "rB+rX",
        "(rA+rX)/(rB+rX)",
    ]
    C_pool = [("0", -1, None)] + dedup_pool(c_exprs, max_cx=3)
    for k in (1, 2, 3, 4, 5, 6):
        C_pool.append((str(k), 1, np.full(tr_cols["n"], float(k))))

    # Pool D: nonlinear/rational/windowed packing functions of base coordinates (complexity 0..5)
    base_u = [
        "rA/rB", "rB/rA", "rX/rB", "rB/rX", "rA/rX", "rX/rA",
        "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)", "rA/(rB+rX)", "rX/(rB+rX)",
        "(rA-rB)/rX", "(rA-rB)/rB", "(rX-rB)/rB", "(rA+rX)/rB", "(rB+rX)/rA",
        "rA", "rB", "rX", "rA+rB", "rA-rB", "rB+rX", "rA+rX",
        "nA/nB", "nB/nA", "nA/(-nX)", "nB/(-nX)", "nA", "nB",
    ]
    d_exprs = list(base_u)
    for u in base_u:
        # check base complexity first
        res = eval_expr_on(u, tr_cols)
        if res is None:
            continue
        cu = res[0]
        if cu <= 4:
            d_exprs += [f"log({u})", f"sqrt({u})", f"exp({u})", f"exp(-({u}))", f"abs({u})"]
        if cu <= 3:
            d_exprs += [f"({u})**2", f"({u})**(-1)", f"({u})**(-2)", f"({u})**3", f"1/({u})"]
            d_exprs += [f"({u})**nA", f"({u})**(-nA)", f"({u})**(-nX)", f"({u})**nB"]
            d_exprs += [f"log({u})**2", f"1/log({u})", f"sqrt(log({u}))"]
        if cu <= 2:
            d_exprs += [
                f"({u})/log({u})", f"({u})*log({u})", f"log({u})/({u})",
                f"sqrt({u})/log({u})", f"exp({u})/({u})", f"({u})/exp({u})",
                f"({u})/(({u})-1)", f"({u})/(({u})+1)",
                f"({u})+1/({u})", f"({u})-1/({u})",
                f"({u})+({u})**(-1)",
                f"log({u})/(({u})-1)",
                f"({u})/(({u})-nA)", f"({u})/(({u})+nA)",
            ]
            for k in (1, 2, 3):
                d_exprs += [f"abs(({u})-{k})", f"(({u})-{k})**2"]
        if cu <= 1:
            d_exprs += [
                f"({u})**2/log({u})", f"({u})/log({u})**2",
                f"({u})/(log({u})+1)", f"(({u})+1)/log({u})",
                f"({u})/sqrt(log({u}))", f"exp({u})/log({u})",
                f"({u})/(({u})-rX/rB)", f"({u})/log(({u})+1)",
                f"({u})/log(({u})**2)", f"(({u})**2)/(({u})-1)",
            ]
    D_pool = dedup_pool(d_exprs, max_cx=5)
    return A_pool, B_pool, C_pool, D_pool


def run_search(stage: str = "all"):
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)

    A_pool, B_pool, C_pool, D_pool = build_pools(tr_cols)
    print(f"Pools built in {time.time()-t0:.2f}s: |A|={len(A_pool)}, |B|={len(B_pool)}, |C|={len(C_pool)}, |D|={len(D_pool)}")

    CUTOFF = 0.870
    top_by_c: dict[int, dict[str, float]] = {5: {}, 6: {}, 7: {}, 8: {}}
    counts_by_c = {5: 0, 6: 0, 7: 0, 8: 0}

    BATCH_SIZE = 4096
    buf_exprs: list[str] = []
    buf_cxs: list[int] = []
    buf_vecs: list[np.ndarray] = []

    def flush():
        nonlocal buf_exprs, buf_cxs, buf_vecs
        if not buf_exprs:
            return
        V = np.vstack(buf_vecs)
        accs = fast_stump_acc_batch(V, y_tr)
        for e, cx, acc in zip(buf_exprs, buf_cxs, accs):
            counts_by_c[cx] += 1
            if acc >= CUTOFF:
                prev = top_by_c[cx].get(e)
                if prev is None or acc > prev:
                    top_by_c[cx][e] = float(acc)
        buf_exprs, buf_cxs, buf_vecs = [], [], []

    def push(cx: int, expr: str, vec: np.ndarray):
        if cx < 5 or cx > 8:
            return
        buf_exprs.append(expr)
        buf_cxs.append(cx)
        buf_vecs.append(vec)
        if len(buf_exprs) >= BATCH_SIZE:
            flush()

    A_c01 = [x for x in A_pool if x[1] <= 1]
    A_c2 = [x for x in A_pool if x[1] == 2]
    V_a2 = np.vstack([x[2] for x in A_c2])
    acc_a2 = fast_stump_acc_batch(V_a2, y_tr)
    A_top2 = A_c01 + [A_c2[i] for i in np.argsort(-acc_a2)[:16]]

    with np.errstate(all="ignore"):
        if stage in ("1", "all"):
            print("Stage 1: Streaming A op1 (B op2 D)...")
            # Stream B x D x A without storing large intermediate arrays in RAM
            B_s1 = [x for x in B_pool if x[1] <= 1]  # '1', vars, simple ratios, ints 2..4
            D_s1 = [x for x in D_pool if x[1] <= 5]
            for ae, ac, av in A_top2:
                for de, dc, dv in D_s1:
                    # B = '1': A op1 D
                    cx0 = ac + dc + 1
                    if 5 <= cx0 <= 8:
                        push(cx0, f"({ae}+({de}))", av + dv)
                        push(cx0, f"({ae}-({de}))", av - dv)
                        push(cx0, f"({ae}*({de}))", av * dv)
                        push(cx0, f"({ae}/({de}))", av / dv)
                    # B != '1': A op1 (B * D) and A op1 (D / B)
                    for be, bc, bv in B_s1:
                        if bc < 0:
                            continue
                        cx = ac + bc + dc + 2
                        if cx < 5 or cx > 8:
                            continue
                        bd_mul = bv * dv
                        bd_div = dv / bv
                        push(cx, f"({ae}+({be}*({de})))", av + bd_mul)
                        push(cx, f"({ae}-({be}*({de})))", av - bd_mul)
                        push(cx, f"({ae}+( ({de})/{be} ))", av + bd_div)
                        push(cx, f"({ae}-( ({de})/{be} ))", av - bd_div)
            flush()
            print(f"  After Stage 1 ({time.time()-t0:.1f}s): counts={counts_by_c}, hits(>={CUTOFF})="
                  f"{ {c: len(d) for c, d in top_by_c.items()} }")

        if stage in ("2", "all"):
            print("Stage 2: Streaming factored 3-piece A +/- B*(C +/- D) and A +/- (C +/- D)/B...")
            # Focused, memory-safe, exact grid around packing + charge interactions (includes tau!)
            A_s2 = [x for x in A_pool if x[1] <= 1]  # all cx<=1 (rX/rB, rB/rX, rA/rB, rX-rB, nA, ...)
            B_s2 = [x for x in B_pool if x[1] <= 0] + [x for x in B_pool if x[0] in ("2", "3", "nA/(-nX)", "nB/(-nX)", "nA/nB", "rX/rB", "rA/rB")]
            C_s2 = [x for x in C_pool if x[1] == 0] + [x for x in C_pool if x[0] in ("1", "2", "3", "4", "nA/(-nX)", "nA/nB", "rA/rB", "rX/rB")]
            # Keep D_s2 to cx <= 4 (radius/charge nonlinearities, including (rA/rB)/log(rA/rB) at cx=4!)
            D_s2 = [x for x in D_pool if x[1] <= 4]
            # Filter D_s2 to radius/mixed terms + top 120 by train_acc or residual with rX/rB
            if len(D_s2) > 220:
                Vd = np.vstack([x[2] for x in D_s2])
                ad = fast_stump_acc_batch(Vd, y_tr)
                keep_idx = set(np.argsort(-ad)[:120].tolist())
                # Also always keep all cx <= 2 and all log/ratio U-shaped terms (e.g., '/log(')
                for i, (de, dc, _) in enumerate(D_s2):
                    if dc <= 2 or "/log(" in de or "*log(" in de or "**2" in de or "abs(" in de:
                        keep_idx.add(i)
                D_s2 = [D_s2[i] for i in sorted(keep_idx)]
            print(f"  Stage 2 grid: |A|={len(A_s2)}, |B|={len(B_s2)}, |C|={len(C_s2)}, |D|={len(D_s2)}")
            for ce, cc, cv in C_s2:
                for de, dc, dv in D_s2:
                    cd_cx = cc + dc + 1
                    if cd_cx > 6:
                        continue
                    for op3, cdv in (("-", cv - dv), ("+", cv + dv)):
                        cde = f"({ce}{op3}({de}))"
                        # B = '1': A +/- (C +/- D)
                        for ae, ac, av in A_s2:
                            cx = ac + cd_cx + 1
                            if 5 <= cx <= 8:
                                push(cx, f"({ae}+{cde})", av + cdv)
                                push(cx, f"({ae}-{cde})", av - cdv)
                        # B != '1'
                        for be, bc, bv in B_s2:
                            if bc < 0:
                                continue
                            mcx = bc + cd_cx + 1
                            if mcx > 7:
                                continue
                            mv_mul = bv * cdv
                            mv_div = cdv / bv
                            for ae, ac, av in A_s2:
                                cx = ac + mcx + 1
                                if cx < 5 or cx > 8:
                                    continue
                                push(cx, f"({ae}+({be}*{cde}))", av + mv_mul)
                                push(cx, f"({ae}-({be}*{cde}))", av - mv_mul)
                                push(cx, f"({ae}+({cde}/{be}))", av + mv_div)
                                push(cx, f"({ae}-({cde}/{be}))", av - mv_div)
            flush()
            print(f"  After Stage 2 ({time.time()-t0:.1f}s): counts={counts_by_c}, hits(>={CUTOFF})="
                  f"{ {c: len(d) for c, d in top_by_c.items()} }")

        if stage in ("3", "all"):
            print("Stage 3: Streaming windowed forms A +/- abs(C-D) and A +/- (C-D)**2...")
            A_s3 = A_top2
            C_s3 = [x for x in C_pool if x[1] >= 0 and x[1] <= 1]
            D_s3 = [x for x in D_pool if x[1] <= 3]
            for ce, cc, cv in C_s3:
                for de, dc, dv in D_s3:
                    if cc + dc + 1 > 5:
                        continue
                    diff = cv - dv
                    # abs(C - D) -> cx = cc + dc + 2
                    acx = cc + dc + 2
                    if acx <= 6:
                        avw = np.abs(diff)
                        we = f"abs({ce}-({de}))"
                        for ae, ac, av in A_s3:
                            cx = ac + acx + 1
                            if 5 <= cx <= 8:
                                push(cx, f"({ae}+{we})", av + avw)
                                push(cx, f"({ae}-{we})", av - avw)
                    # (C - D)**2 -> cx = cc + dc + 3
                    scx = cc + dc + 3
                    if scx <= 6:
                        svw = diff * diff
                        we = f"(({ce}-({de}))**2)"
                        for ae, ac, av in A_s3:
                            cx = ac + scx + 1
                            if 5 <= cx <= 8:
                                push(cx, f"({ae}+{we})", av + svw)
                                push(cx, f"({ae}-{we})", av - svw)
            flush()
            print(f"  After Stage 3 ({time.time()-t0:.1f}s): counts={counts_by_c}, hits(>={CUTOFF})="
                  f"{ {c: len(d) for c, d in top_by_c.items()} }")

    # Rank survivors strictly on train: compute inner_cv and train_loao for top distinct per complexity
    print("\nComputing inner-CV & train-LOAO on top train survivors per complexity...")
    summary = {
        "engine": f"templates_stage_{stage}",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_evaluated_by_c": counts_by_c,
        "n_evaluated_total": int(sum(counts_by_c.values())),
        "cutoff_train_acc": CUTOFF,
        "survivors_by_c": {},
    }

    for cx in (5, 6, 7, 8):
        items = sorted(top_by_c[cx].items(), key=lambda kv: (-kv[1], kv[0]))
        distinct_survivors = []
        seen_bits = set()
        for expr, tr_acc in items[:1500]:
            res = eval_expr_on(expr, tr_cols)
            if res is None:
                continue
            real_cx, v_tr = res
            if real_cx != cx:
                continue
            m = eval_train_inner_metrics(v_tr, tr_cols, inner_folds)
            if m["train_pred_bits"] in seen_bits:
                continue
            seen_bits.add(m["train_pred_bits"])
            distinct_survivors.append({
                "expression": expr,
                "complexity": real_cx,
                "train_acc": m["train_acc"],
                "inner_cv": m["inner_cv"],
                "train_loao": m["train_loao"],
                "train_loao_min": m["train_loao_min"],
                "train_pred_bits": m["train_pred_bits"],
            })
            if len(distinct_survivors) >= 150:
                break
        summary["survivors_by_c"][str(cx)] = distinct_survivors
        print(f"\nComplexity {cx}: evaluated={counts_by_c[cx]}, hits(>={CUTOFF})={len(items)}, distinct_train_behaviors={len(distinct_survivors)}")
        by_icv = sorted(distinct_survivors, key=lambda r: (-r["inner_cv"], -r["train_acc"]))
        by_tloao = sorted(distinct_survivors, key=lambda r: (-r["train_loao"], -r["inner_cv"]))
        print("  Top 5 by inner_cv (train-only):")
        for r in by_icv[:5]:
            print(f"    tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")
        print("  Top 5 by train_loao (train-only):")
        for r in by_tloao[:5]:
            print(f"    tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")

    out_path = OUT_DIR / f"templates_stage_{stage}.json"
    save_json(out_path, summary)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["1", "2", "3", "all"])
    args = ap.parse_args()
    run_search(args.stage)
