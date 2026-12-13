#!/usr/bin/env python3
"""Engine 2: Unbiased complementarity-guided bottom-up beam search (complexity 5-8).

Builds exact deduplicated subexpressions at c = 0, 1, 2, then expands bottom-up
to c = 3, 4, 5, 6, 7, 8 using a multi-channel beam selected strictly on the
460 `train` rows:
  - Channel 1: direct train stump accuracy (diverse binary predictions)
  - Channel 2: complementarity with residuals of low-complexity anchors
               (rX/rB, (rA+rX)/(rB+rX), nA, and best previous-level model)
  - Channel 3: train-internal LOAO balanced accuracy (strictly within train=460)

No test rows or full-576 labels are ever touched during search or beam selection.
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


def normalize_rows(V: np.ndarray) -> np.ndarray:
    """Zero-mean unit-norm per row (non-finite replaced by 0) for fast residual correlation."""
    fin = np.isfinite(V)
    W = np.where(fin, V, 0.0)
    # Clip extreme values to prevent float overflow in dot products
    W = np.clip(W, -1e6, 1e6)
    cnt = np.maximum(fin.sum(axis=1, keepdims=True), 1)
    mean = W.sum(axis=1, keepdims=True) / cnt
    W = np.where(fin, W - mean, 0.0)
    norm = np.sqrt((W * W).sum(axis=1, keepdims=True))
    return np.where(norm > 1e-12, W / np.maximum(norm, 1e-12), 0.0)


def build_anchor_residuals(tr_cols: dict) -> np.ndarray:
    """Compute standardized error/residual target vectors on train=460 for complementarity."""
    y = tr_cols["label"].astype(float)
    anchors = [
        "rX/rB",
        "(rA+rX)/(rB+rX)",
        "nA",
        "rA/rB",
    ]
    res_list = [y.copy()]
    for expr in anchors:
        m = score.TrackA(expr)
        v = score.evaluate(m.tree, tr_cols)
        st = score.fit_stump(v, tr_cols["label"])
        pred = score.apply_stump(v, *st).astype(float)
        # Residual: nonzero where anchor is wrong, weighted toward errors
        err = y - pred  # +2 on FN, -2 on FP, 0 on correct
        if np.linalg.norm(err) > 1e-9:
            res_list.append(err)
        # Also continuous correlation residual on just the misclassified subset
        wrong = (pred != y)
        w_y = np.where(wrong, y, 0.0)
        if np.linalg.norm(w_y) > 1e-9:
            res_list.append(w_y)
    R = np.vstack(res_list).T  # shape (460, K)
    R = R - R.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(R, axis=0, keepdims=True)
    R = R / np.maximum(norms, 1e-12)
    return R


def run_beam_search():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    n_tr = tr_cols["n"]
    probe = np.linspace(0, n_tr - 1, 16, dtype=int)
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)
    R_anchors = build_anchor_residuals(tr_cols)  # (460, K)

    # Global unsupervised value dedup across levels so we keep lowest complexity per vector
    seen_vec: dict = {}
    beams: dict[int, list[tuple[str, np.ndarray, float]]] = {c: [] for c in range(9)}
    counts_by_c = {c: 0 for c in range(9)}
    top_hits_by_c: dict[int, dict[str, float]] = {5: {}, 6: {}, 7: {}, 8: {}}

    # Level 0: 6 tau-class variables
    for name in score.TAU_INPUTS:
        v = tr_cols[name].astype(float)
        k = canon_subexpr_key(v, probe)
        seen_vec[k] = (0, name)
        acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
        beams[0].append((name, v, acc))
    counts_by_c[0] = len(beams[0])

    consts = [(str(k), np.full(n_tr, float(k))) for k in range(1, 7)]

    # Beam sizes per level (kept compact so c=0..8 finishes in ~60-90s and <400MB)
    # Pair caps (ca, cb) keep total raw candidates per level around 150k-450k
    BEAM_DIRECT = {1: 188, 2: 260, 3: 240, 4: 240, 5: 220, 6: 200, 7: 200, 8: 250}
    BEAM_COMP = {1: 0, 2: 140, 3: 160, 4: 160, 5: 140, 6: 120, 7: 120, 8: 0}
    CUTOFF_HIGH = 0.865

    for c in range(1, 9):
        t_lvl = time.time()
        # Collect candidates in chunks, score on train, keep top direct + top complementary
        cand_exprs: list[str] = []
        cand_vecs: list[np.ndarray] = []
        cand_accs: list[float] = []
        cand_comp: list[float] = []

        # Local dedup within this level before scoring (fast)
        buf_e: list[str] = []
        buf_v: list[np.ndarray] = []
        BATCH = 4096

        # Dynamic anchor residual: include best expression from c-1!
        R_curr = R_anchors
        if c >= 2 and beams[c - 1]:
            best_prev = max(beams[c - 1], key=lambda x: x[2])
            st = score.fit_stump(np.where(np.isfinite(best_prev[1]), best_prev[1], np.nan), y_tr)
            pred_prev = score.apply_stump(np.where(np.isfinite(best_prev[1]), best_prev[1], np.nan), *st).astype(float)
            err_prev = y_tr.astype(float) - pred_prev
            if np.linalg.norm(err_prev) > 1e-9:
                e_col = (err_prev - err_prev.mean())
                e_col = e_col / max(float(np.linalg.norm(e_col)), 1e-12)
                R_curr = np.column_stack([R_anchors, e_col])

        # Maintain rolling top lists to avoid storing 500k vectors in RAM!
        keep_direct: list[tuple[float, str, np.ndarray]] = []
        keep_comp: list[tuple[float, str, np.ndarray]] = []
        MAX_KEEP_D = max(BEAM_DIRECT[c] * 3, 600)
        MAX_KEEP_C = max(BEAM_COMP[c] * 3, 400)

        def flush_batch():
            nonlocal buf_e, buf_v, keep_direct, keep_comp
            if not buf_e:
                return
            V = np.vstack(buf_v)
            V = np.where(np.isfinite(V), V, np.nan)
            accs = fast_stump_acc_batch(V, y_tr)
            # Complementarity score: max |corr| across residual columns
            Wn = normalize_rows(V)
            corrs = np.abs(Wn @ R_curr).max(axis=1)

            counts_by_c[c] += len(buf_e)

            # Record high-scoring hits for c in 5..8
            if c >= 5:
                hi = np.flatnonzero(accs >= CUTOFF_HIGH)
                for i in hi:
                    e = buf_e[i]
                    a = float(accs[i])
                    prev = top_hits_by_c[c].get(e)
                    if prev is None or a > prev:
                        top_hits_by_c[c][e] = a

            if c <= 1:
                # Keep everything at c=1
                for i in range(len(buf_e)):
                    keep_direct.append((float(accs[i]), buf_e[i], V[i]))
            else:
                # Take top chunk candidates for direct and comp
                k_d = min(len(buf_e), 120)
                idx_d = np.argpartition(-accs, k_d - 1)[:k_d] if len(buf_e) > k_d else np.arange(len(buf_e))
                for i in idx_d:
                    keep_direct.append((float(accs[i]), buf_e[i], V[i]))
                if BEAM_COMP[c] > 0:
                    k_c = min(len(buf_e), 100)
                    idx_c = np.argpartition(-corrs, k_c - 1)[:k_c] if len(buf_e) > k_c else np.arange(len(buf_e))
                    for i in idx_c:
                        keep_comp.append((float(corrs[i]), buf_e[i], V[i]))
                # Prune rolling buffers periodically
                if len(keep_direct) > MAX_KEEP_D * 2:
                    keep_direct.sort(key=lambda x: -x[0])
                    keep_direct = keep_direct[:MAX_KEEP_D]
                if len(keep_comp) > MAX_KEEP_C * 2:
                    keep_comp.sort(key=lambda x: -x[0])
                    keep_comp = keep_comp[:MAX_KEEP_C]
            buf_e, buf_v = [], []

        def emit(expr: str, v: np.ndarray):
            # Cheap finite/const filter before batching
            fin = np.isfinite(v)
            if int(fin.sum()) < 360:  # at least ~78% finite on train
                return
            buf_e.append(expr)
            buf_v.append(v)
            if len(buf_e) >= BATCH:
                flush_batch()

        with np.errstate(all="ignore"):
            # 1) Unary functions on beams[c-1]
            for ea, va, _ in beams[c - 1]:
                emit(f"log({ea})", np.log(va))
                emit(f"log(-({ea}))", np.log(-va))
                emit(f"sqrt({ea})", np.sqrt(va))
                emit(f"sqrt(-({ea}))", np.sqrt(-va))
                emit(f"exp({ea})", np.exp(va))
                emit(f"exp(-({ea}))", np.exp(-va))
                emit(f"abs({ea})", np.abs(va))

            # 2) Binary ops on (ca, cb) with ca + cb = c - 1
            for ca in range(c):
                cb = c - 1 - ca
                if ca > cb:
                    continue
                la = beams[ca]
                lb = beams[cb]
                # Cap pair counts for deep combinations so every level finishes quickly
                if c >= 4 and len(la) * len(lb) > 45000:
                    cap_a = min(len(la), 220 if ca <= 2 else 180)
                    cap_b = min(len(lb), max(60, 45000 // max(cap_a, 1)))
                    la_use = la[:cap_a]
                    lb_use = lb[:cap_b]
                else:
                    la_use = la
                    lb_use = lb

                for i, (ea, va, _) in enumerate(la_use):
                    j_start = i if (ca == cb and la_use is lb_use) else 0
                    for j in range(j_start, len(lb_use)):
                        eb, vb, _ = lb_use[j]
                        emit(f"({ea}+{eb})", va + vb)
                        emit(f"({ea}-{eb})", va - vb)
                        emit(f"({ea}*{eb})", va * vb)
                        emit(f"({ea}/{eb})", va / vb)
                        if ca != cb or i != j:
                            emit(f"({eb}/{ea})", vb / va)
                        # Power ops: restrict exponent to moderate range to avoid garbage overflow
                        if cb <= 1 or (ca <= 1 and cb <= 2):
                            emit(f"({ea}**{eb})", np.power(va, vb))
                            emit(f"({ea}**(-{eb}))", np.power(va, -vb))
                        if (ca != cb or i != j) and (ca <= 1 or (cb <= 1 and ca <= 2)):
                            emit(f"({eb}**{ea})", np.power(vb, va))
                            emit(f"({eb}**(-{ea}))", np.power(vb, -va))

            # 3) Binary ops with integer constants 1..6 (complexity c = (c-2) + 1 + 1)
            if c >= 2:
                la_c = beams[c - 2][:220]
                for ea, va, _ in la_c:
                    for cs, cv in consts:
                        emit(f"({ea}+{cs})", va + cv)
                        emit(f"({ea}-{cs})", va - cv)
                        if cs != "1":
                            emit(f"({ea}*{cs})", va * cv)
                            emit(f"({ea}/{cs})", va / cv)
                            emit(f"({ea}**{cs})", np.power(va, cv))
                            emit(f"({ea}**(-{cs}))", np.power(va, -cv))
                        emit(f"({cs}/{ea})", cv / va)

            flush_batch()

        # Build deduplicated beam[c] from keep_direct + keep_comp
        keep_direct.sort(key=lambda x: -x[0])
        keep_comp.sort(key=lambda x: -x[0])

        level_beam: list[tuple[str, np.ndarray, float]] = []
        # First add direct leaders (deduplicated by canon_subexpr_key against seen_vec)
        d_added = 0
        for acc, expr, v in keep_direct:
            k = canon_subexpr_key(v, probe)
            if k is None or k in seen_vec:
                continue
            seen_vec[k] = (c, expr)
            level_beam.append((expr, v, acc))
            d_added += 1
            if c > 1 and d_added >= BEAM_DIRECT[c]:
                break

        # Next add complementary leaders
        c_added = 0
        for comp_sc, expr, v in keep_comp:
            if c_added >= BEAM_COMP[c]:
                break
            k = canon_subexpr_key(v, probe)
            if k is None or k in seen_vec:
                continue
            seen_vec[k] = (c, expr)
            acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
            level_beam.append((expr, v, acc))
            c_added += 1

        # Sort beam so direct leaders + diverse high-acc sit near front for pair capping
        # Interleave direct and comp so pair capping preserves BOTH channels!
        direct_part = level_beam[:d_added]
        comp_part = level_beam[d_added:]
        interleaved = []
        ia = ib = 0
        while ia < len(direct_part) or ib < len(comp_part):
            if ia < len(direct_part):
                interleaved.append(direct_part[ia])
                ia += 1
            if ia < len(direct_part):
                interleaved.append(direct_part[ia])
                ia += 1
            if ib < len(comp_part):
                interleaved.append(comp_part[ib])
                ib += 1
        beams[c] = interleaved

        best_acc = max((x[2] for x in beams[c]), default=0.0)
        best_e = max(beams[c], key=lambda x: x[2])[0] if beams[c] else ""
        print(
            f"c={c}: eval={counts_by_c[c]:7d}  beam={len(beams[c]):4d} (dir={d_added}, comp={c_added})  "
            f"best_train={best_acc:.4f}  dt={time.time()-t_lvl:.1f}s  expr={best_e[:70]}"
        )

    # Evaluate inner_cv and train_loao on top distinct survivors for c=5..8
    print("\nEvaluating inner-CV & train-LOAO on top unbiased-beam survivors (c=5..8)...")
    summary = {
        "engine": "unbiased_beam_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_evaluated_by_c": counts_by_c,
        "n_evaluated_c5_8": int(sum(counts_by_c[c] for c in (5, 6, 7, 8))),
        "cutoff_train_acc": CUTOFF_HIGH,
        "survivors_by_c": {},
    }
    for cx in (5, 6, 7, 8):
        # Merge top_hits_by_c and beam[cx]
        pool = dict(top_hits_by_c[cx])
        for e, v, acc in beams[cx]:
            if e not in pool or acc > pool[e]:
                pool[e] = acc
        items = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))
        distinct = []
        seen_bits = set()
        for expr, _ in items[:1000]:
            try:
                tree, real_cx, names = score.parse_expression(expr)
            except score.ExpressionError:
                continue
            if real_cx != cx or not (names <= set(score.TAU_INPUTS)):
                continue
            v_tr = score.evaluate(tree, tr_cols)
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
        print(f"\nComplexity {cx}: evaluated={counts_by_c[cx]}, distinct_survivors={len(distinct)}")
        for r in sorted(distinct, key=lambda x: (-x["inner_cv"], -x["train_acc"]))[:5]:
            print(f"  [icv]  tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f}  {r['expression']}")
        for r in sorted(distinct, key=lambda x: (-x["train_loao"], -x["inner_cv"]))[:5]:
            print(f"  [loao] tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f}  {r['expression']}")

    save_json(OUT_DIR / "beam_c5_8.json", summary)
    print(f"\nSaved to {OUT_DIR / 'beam_c5_8.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_beam_search()
