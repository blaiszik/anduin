#!/usr/bin/env python3
"""Engine 3: Dimensionless tau-class search (complexity 5-8).

Explores scale-invariant (unit-independent) tau-class expressions built strictly
from dimensionless radius ratios and charges {nA, nB, nX}, answering:
  1. What complexity 5-8 achieves WITHOUT Ångström-unit-dependent power towers
     (like rX**(rB**(-rA))) or NaN domain-gating?
  2. Directly testing Wells's Round 1 handoff: can a complexity <= 8 tau-class
     form achieve a U-shape minimum near rA/rB ~ 2.3-2.5 (or an alternative
     dimensionless packing+charge balance) that ties tau on CV and improves LOAO?

All search scoring and selection uses strictly the 460 `train` rows.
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
    save_json,
)
import score

OUT_DIR = Path(__file__).resolve().parent / "cache"


def eval_expr_on(expr: str, cols: dict):
    try:
        tree, cx, names = score.parse_expression(expr)
    except score.ExpressionError:
        return None
    if not (names <= set(score.TAU_INPUTS)):
        return None
    v = score.evaluate(tree, cols)
    return cx, v


def run_dimensionless_search():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    n_tr = tr_cols["n"]
    probe = np.linspace(0, n_tr - 1, 16, dtype=int)
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)

    # Build a rich library of strictly dimensionless subexpressions (scale-invariant
    # under (rA, rB, rX) -> (lambda*rA, lambda*rB, lambda*rX)).
    # Verify scale invariance numerically on a scaled copy of tr_cols!
    scaled_cols = dict(tr_cols)
    for rk in ("rA", "rB", "rX"):
        scaled_cols[rk] = tr_cols[rk] * 1.7320508

    def is_dimensionless(expr: str) -> tuple[int, np.ndarray] | None:
        res1 = eval_expr_on(expr, tr_cols)
        if res1 is None:
            return None
        cx, v1 = res1
        if not np.all(np.isfinite(v1)):  # enforce strictly finite everywhere on train
            return None
        res2 = eval_expr_on(expr, scaled_cols)
        if res2 is None:
            return None
        _, v2 = res2
        if not np.all(np.isfinite(v2)):
            return None
        if float(np.max(np.abs(v1 - v2))) > 1e-8 * (1.0 + float(np.max(np.abs(v1)))):
            return None
        return cx, v1

    # Dimensionless base primitives (cx <= 3)
    raw_prims = [
        # Charges (cx 0)
        "nA", "nB", "-nX",
        # Charge combos (cx 1-2)
        "nA/nB", "nB/nA", "nA/(-nX)", "nB/(-nX)", "nA*nB", "nA*(-nX)", "nB*(-nX)",
        "nA**2", "nB**2", "nA+nB", "nB-nA", "nA-nB", "sqrt(nA)", "log(nA)", "exp(nA)", "exp(-nA)",
        "sqrt(nB)", "log(nB)", "log(-nX)", "sqrt(-nX)",
        # Dimensionless radius ratios (cx 1)
        "rX/rB", "rB/rX", "rA/rB", "rB/rA", "rA/rX", "rX/rA",
        # 2-op dimensionless radius combinations (cx 2-3)
        "(rA+rX)/rB", "(rB+rX)/rA", "(rA-rB)/rX", "(rX-rB)/rA", "(rA-rX)/rB",
        "(rA+rB)/rX", "(rX-rB)/rB", "(rA-rB)/rB", "(rA-rB)/rA", "(rX-rA)/rB",
        "rB/(rA-rB)", "rA/(rA-rB)", "rX/(rA-rB)", "rB/(rB+rX)", "rX/(rB+rX)",
        "rA/(rB+rX)", "rA/(rA+rX)", "rX/(rA+rX)", "rB/(rA+rX)", "rB/(rA+rB)", "rA/(rA+rB)",
        "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)", "(rA+rB)/(rB+rX)", "(rA-rB)/(rB+rX)",
        "rA/(rX-rB)", "rB/(rX-rB)", "rX/(rX-rB)",
    ]

    # Expand with unary/U-shape/power transforms of dimensionless radius ratios
    ratios = [
        "rA/rB", "rB/rA", "rX/rB", "rB/rX", "rA/rX", "rX/rA",
        "(rA+rX)/(rB+rX)", "(rA+rX)/rB", "(rB+rX)/rA", "(rA-rB)/rX",
        "rA/(rA-rB)", "rB/(rA-rB)", "rX/(rA-rB)", "rA/(rB+rX)", "rX/(rB+rX)",
    ]
    raw_shapes = list(raw_prims)
    for u in ratios:
        raw_shapes += [
            f"log({u})", f"sqrt({u})", f"exp({u})", f"exp(-({u}))",
            f"({u})**2", f"({u})**3", f"({u})**(-2)",
            f"({u})/log({u})", f"({u})*log({u})", f"log({u})/({u})",
            f"1/log({u})", f"sqrt({u})/log({u})", f"({u})/sqrt(log({u}))",
            f"log({u})**2", f"({u})**2/log({u})", f"({u})/log({u})**2",
            f"exp({u})/({u})", f"({u})/exp({u})", f"exp({u})/(({u})**2)",
            f"({u})/log(({u})+1)", f"(({u})+1)/log({u})", f"({u})/(log({u})+1)",
            f"({u})**nA", f"({u})**(-nA)", f"({u})**(-nX)", f"({u})**nB",
            f"({u})**(1/nA)", f"({u})**(nA/nB)", f"({u})**(nA/(-nX))",
        ]
        for k in (1, 2, 3, 4):
            raw_shapes += [
                f"abs(({u})-{k})", f"(({u})-{k})**2",
                f"({u})/log({k}*({u}))", f"({u})/log(({u})**{k})",
            ]
    # Explicit U-shapes around rA/rB = 2.0..2.7 (directly addressing Wells's handoff!)
    raw_shapes += [
        "rA/rB + rB/(rA-rB)",
        "rA/rB + rA/(rA-rB)",
        "rA/rB + rX/(rA-rB)",
        "rA/rB + 2*rB/(rA-rB)",
        "rA/rB + 2/(rA/rB-1)",
        "(rA/rB)/log(rA/rB)",
        "(rA/rB)/sqrt(log(rA/rB))",
        "rA/(rB*log(rA/rB))",
        "rA/(rB*sqrt(log(rA/rB)))",
        "exp(rA/rB)/(rA/rB)",
        "exp(rA/rB)/((rA/rB)**2)",
        "rA/rB + exp(-rA/rB)",
        "rA/rB + rB/rA",
        "rA/rB + 2*rB/rA",
        "rA/rB + 3*rB/rA",
        "rA/rB + 4*rB/rA",
        "rA/rB + 5*rB/rA",
        "rA/rB + 6*rB/rA",
        "(rA/rB)**2 + 12*rB/rA",
        "rA/rB + (rB/rA)**2",
        "rA/rB + exp(rB/rA)",
        "(rA/rB)/log(2*rA/rB)",
        "rA/rB + rX/rA",
        "rA/rB + 2*rX/rA",
        "rA/rB + 3*rX/rA",
        "rA/rB + rB/(rA-rB) + rX/rB",
    ]

    # Deduplicate dimensionless pool by exact vector (keeping minimal complexity)
    seen = {}
    for e in raw_shapes:
        res = is_dimensionless(e)
        if res is None:
            continue
        cx, v = res
        if cx > 5:
            continue
        k = canon_subexpr_key(v, probe)
        if k is None:
            continue
        if k not in seen or cx < seen[k][1]:
            seen[k] = (e, cx, v)

    D_pool = sorted(seen.values(), key=lambda x: (x[1], x[0]))
    print(f"Dimensionless pool built in {time.time()-t0:.2f}s: {len(D_pool)} unique finite scale-invariant forms (cx <= 5)")

    # Compact A, B, C dimensionless pools for structured 2-piece & 3-piece composition (cx 5..8)
    A_exprs = [
        "rX/rB", "rB/rX", "rA/rB", "rB/rA", "rA/rX", "rX/rA",
        "nA", "nB", "-nX", "nA/nB", "nA/(-nX)", "nB/(-nX)",
        "(rA+rX)/rB", "(rB+rX)/rA", "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)",
        "rX/(rB+rX)", "rB/(rB+rX)", "rA/(rB+rX)", "rA/(rA+rX)", "rX/(rA+rX)",
        "log(rX/rB)", "sqrt(rX/rB)", "exp(rX/rB)", "exp(-rB/rX)", "(rX/rB)**2",
        "(rX-rB)/rB", "(rA-rB)/rX", "(rA-rB)/rB", "rX/(rA-rB)", "rB/(rA-rB)", "rA/(rA-rB)",
        "nA*rX/rB", "(-nX)*rX/rB", "rX/(rB*nA)", "nB*rX/rB",
    ]
    A_pool = []
    for e in A_exprs:
        res = is_dimensionless(e)
        if res is not None and res[0] <= 3:
            A_pool.append((e, res[0], res[1]))

    B_exprs = ["nA", "nB", "-nX", "nA/(-nX)", "nB/(-nX)", "nA/nB", "nB/nA", "rX/rB", "rB/rX", "rA/rB", "rB/rA", "sqrt(nA)", "log(nA)", "nA**2", "2", "3", "4"]
    B_pool = [("1", -1, None)]
    for e in B_exprs:
        if e.isdigit():
            B_pool.append((e, 1, np.full(n_tr, float(e))))
        else:
            res = is_dimensionless(e)
            if res is not None and res[0] <= 2:
                B_pool.append((e, res[0], res[1]))

    C_exprs = ["nA", "nB", "-nX", "nA/(-nX)", "nB/(-nX)", "nA/nB", "rX/rB", "rA/rB", "rB/rX", "rA/rX", "1", "2", "3", "4", "5", "6"]
    C_pool = [("0", -1, None)]
    for e in C_exprs:
        if e.isdigit():
            C_pool.append((e, 1, np.full(n_tr, float(e))))
        else:
            res = is_dimensionless(e)
            if res is not None and res[0] <= 1:
                C_pool.append((e, res[0], res[1]))

    CUTOFF = 0.875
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
        # 1) Direct A op1 (B op2 D)
        for ae, ac, av in A_pool:
            for de, dc, dv in D_pool:
                cx0 = ac + dc + 1
                if 5 <= cx0 <= 8:
                    push(cx0, f"({ae}+({de}))", av + dv)
                    push(cx0, f"({ae}-({de}))", av - dv)
                    push(cx0, f"({ae}*({de}))", av * dv)
                    push(cx0, f"({ae}/({de}))", av / dv)
                for be, bc, bv in B_pool:
                    if bc < 0:
                        continue
                    cx = ac + bc + dc + 2
                    if cx < 5 or cx > 8:
                        continue
                    bm = bv * dv
                    bd = dv / bv
                    push(cx, f"({ae}+({be}*({de})))", av + bm)
                    push(cx, f"({ae}-({be}*({de})))", av - bm)
                    push(cx, f"({ae}+( ({de})/{be} ))", av + bd)
                    push(cx, f"({ae}-( ({de})/{be} ))", av - bd)
        flush()
        print(f"After Phase 1 ({time.time()-t0:.1f}s): counts={counts_by_c}, hits(>={CUTOFF})="
              f"{ {c: len(d) for c, d in top_by_c.items()} }")

        # 2) Factored 3-piece A +/- B*(C +/- D) and A +/- (C +/- D)/B (includes Bartel tau + Wells rational family!)
        A_p2 = [x for x in A_pool if x[1] <= 2]
        B_p2 = [x for x in B_pool if x[1] <= 1]
        C_p2 = [x for x in C_pool if x[1] >= 0]
        D_p2 = [x for x in D_pool if x[1] <= 4]
        for ce, cc, cv in C_p2:
            for de, dc, dv in D_p2:
                cd_cx = cc + dc + 1
                if cd_cx > 6:
                    continue
                for op3, cdv in (("-", cv - dv), ("+", cv + dv)):
                    cde = f"({ce}{op3}({de}))"
                    # B = 1
                    for ae, ac, av in A_p2:
                        cx = ac + cd_cx + 1
                        if 5 <= cx <= 8:
                            push(cx, f"({ae}+{cde})", av + cdv)
                            push(cx, f"({ae}-{cde})", av - cdv)
                    # B != 1
                    for be, bc, bv in B_p2:
                        if bc < 0:
                            continue
                        mcx = bc + cd_cx + 1
                        if mcx > 7:
                            continue
                        mv_m = bv * cdv
                        mv_d = cdv / bv
                        for ae, ac, av in A_p2:
                            cx = ac + mcx + 1
                            if cx < 5 or cx > 8:
                                continue
                            push(cx, f"({ae}+({be}*{cde}))", av + mv_m)
                            push(cx, f"({ae}-({be}*{cde}))", av - mv_m)
                            push(cx, f"({ae}+({cde}/{be}))", av + mv_d)
                            push(cx, f"({ae}-({cde}/{be}))", av - mv_d)
        flush()
        print(f"After Phase 2 ({time.time()-t0:.1f}s): counts={counts_by_c}, hits(>={CUTOFF})="
              f"{ {c: len(d) for c, d in top_by_c.items()} }")

    # Compute strictly train-only inner_cv and train_loao on top distinct survivors
    summary = {
        "engine": "dimensionless_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_evaluated_by_c": counts_by_c,
        "n_evaluated_total": int(sum(counts_by_c.values())),
        "cutoff_train_acc": CUTOFF,
        "survivors_by_c": {},
    }
    for cx in (5, 6, 7, 8):
        items = sorted(top_by_c[cx].items(), key=lambda kv: (-kv[1], kv[0]))
        distinct = []
        seen_bits = set()
        for expr, _ in items[:1500]:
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
            distinct.append({
                "expression": expr,
                "complexity": real_cx,
                "train_acc": m["train_acc"],
                "inner_cv": m["inner_cv"],
                "train_loao": m["train_loao"],
                "train_loao_min": m["train_loao_min"],
                "train_pred_bits": m["train_pred_bits"],
            })
            if len(distinct) >= 150:
                break
        summary["survivors_by_c"][str(cx)] = distinct
        print(f"\nDimensionless c={cx}: eval={counts_by_c[cx]}, hits={len(items)}, distinct={len(distinct)}")
        for r in sorted(distinct, key=lambda x: (-x["inner_cv"], -x["train_acc"]))[:5]:
            print(f"  [icv]  tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")
        for r in sorted(distinct, key=lambda x: (-x["train_loao"], -x["inner_cv"]))[:5]:
            print(f"  [loao] tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")

    save_json(OUT_DIR / "dimensionless_c5_8.json", summary)
    print(f"\nSaved to {OUT_DIR / 'dimensionless_c5_8.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_dimensionless_search()
