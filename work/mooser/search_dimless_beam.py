#!/usr/bin/env python3
"""Engine 4 (Round 2): Dimensionally-typed, strictly scale-invariant bottom-up beam search.

Enforces exact length-dimension typing (dim in {-1, 0, +1}) at every AST node:
  - rA, rB, rX have dim = +1
  - nA, nB, nX and integer literals 1..6 have dim = 0
  - +/- require identical dimensions; */ divide/multiply dimensions within {-1, 0, +1}
  - log, exp, sqrt, and ** are restricted strictly to dim == 0 operands
  - abs preserves dimension
  - Strictly finite_only (zero NaN/inf on all train rows)

Every dim == 0 output is 100% mathematically invariant under arbitrary length-unit
rescaling (Angstroms -> picometers, radii * 100), completely eliminating unit-dependent
power-tower artifacts while searching the full unbiased dimensionless grammar up to c=8.

All search scoring and selection operates strictly on train=460 (direct train accuracy,
anchor-residual complementarity, and train-internal LOAO mean + min-anion).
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
    W = np.clip(V, -1e6, 1e6)
    mean = W.mean(axis=1, keepdims=True)
    W = W - mean
    norm = np.sqrt((W * W).sum(axis=1, keepdims=True))
    return np.where(norm > 1e-12, W / np.maximum(norm, 1e-12), 0.0)


def build_anchor_residuals(tr_cols: dict) -> np.ndarray:
    """Residual target vectors strictly on train=460, including anion-weighted error channels."""
    y = tr_cols["label"].astype(float)
    X_an = tr_cols["X"]
    anchors = [
        "rX/rB",
        "(rA+rX)/(rB+rX)",
        "rX/rB + (rB/rX)*(nX + rB/(rA - rB))",  # our Round 1 c=7 dimless baseline (train-only)
        "nA",
    ]
    res_list = [y.copy()]
    # Anion-focused error channels inside train=460 (especially F and I where transfer is hardest!)
    for an in ("F", "I", "O"):
        m = (X_an == an)
        w = np.where(m, y, 0.0)
        if np.linalg.norm(w) > 1e-9:
            res_list.append(w)

    for expr in anchors:
        m = score.TrackA(expr)
        v = score.evaluate(m.tree, tr_cols)
        st = score.fit_stump(v, tr_cols["label"])
        pred = score.apply_stump(v, *st).astype(float)
        err = y - pred
        if np.linalg.norm(err) > 1e-9:
            res_list.append(err)
        # Also fluoride-specific errors of the anchor inside train=460
        err_f = np.where(X_an == "F", err, 0.0)
        if np.linalg.norm(err_f) > 1e-9:
            res_list.append(err_f)

    R = np.vstack(res_list).T
    R = R - R.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(R, axis=0, keepdims=True)
    return R / np.maximum(norms, 1e-12)


def run_dimless_beam():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    n_tr = tr_cols["n"]
    probe = np.linspace(0, n_tr - 1, 16, dtype=int)
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)
    R_anchors = build_anchor_residuals(tr_cols)

    # seen_vec[(dim, key)] = (min_c, expr)
    seen_vec: dict = {}
    # beams[c][dim] = list of (expr, vec_tr, acc)
    beams: dict[int, dict[int, list[tuple[str, np.ndarray, float]]]] = {
        c: {-1: [], 0: [], 1: []} for c in range(9)
    }
    counts_by_c = {c: 0 for c in range(9)}
    counts_dim0_by_c = {c: 0 for c in range(9)}
    top_hits_by_c: dict[int, dict[str, float]] = {5: {}, 6: {}, 7: {}, 8: {}}

    # Level 0: radii have dim=+1, charges have dim=0
    for name in ("rA", "rB", "rX"):
        v = tr_cols[name].astype(float)
        k = canon_subexpr_key(v, probe)
        seen_vec[(1, k)] = (0, name)
        acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
        beams[0][1].append((name, v, acc))
    for name in ("nA", "nB", "nX"):
        v = tr_cols[name].astype(float)
        k = canon_subexpr_key(v, probe)
        seen_vec[(0, k)] = (0, name)
        acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
        beams[0][0].append((name, v, acc))
    counts_by_c[0] = 6
    counts_dim0_by_c[0] = 3

    consts = [(str(k), np.full(n_tr, float(k))) for k in range(1, 7)]

    # Beam caps per level for dim=0 (rich!) and dim=+/-1 (compact structural lengths)
    CAP_D0_DIR = {1: 200, 2: 320, 3: 320, 4: 300, 5: 280, 6: 260, 7: 260, 8: 350}
    CAP_D0_COMP = {1: 0, 2: 180, 3: 200, 4: 200, 5: 180, 6: 160, 7: 160, 8: 0}
    CAP_D1 = {1: 80, 2: 120, 3: 100, 4: 80, 5: 60, 6: 40, 7: 0, 8: 0}
    CAP_DM1 = {1: 60, 2: 100, 3: 80, 4: 60, 5: 40, 6: 30, 7: 0, 8: 0}
    CUTOFF_HIGH = 0.875

    for c in range(1, 9):
        t_lvl = time.time()
        # Separate rolling buffers by dimension
        buf = {-1: ([], []), 0: ([], []), 1: ([], [])}
        keep_dir: dict[int, list[tuple[float, str, np.ndarray]]] = {-1: [], 0: [], 1: []}
        keep_comp: dict[int, list[tuple[float, str, np.ndarray]]] = {-1: [], 0: [], 1: []}
        BATCH = 4096

        # Add best c-1 dim=0 model residual dynamically
        R_curr = R_anchors
        if c >= 2 and beams[c - 1][0]:
            best_prev = max(beams[c - 1][0], key=lambda x: x[2])
            st = score.fit_stump(best_prev[1], y_tr)
            pred_prev = score.apply_stump(best_prev[1], *st).astype(float)
            err_prev = y_tr.astype(float) - pred_prev
            if np.linalg.norm(err_prev) > 1e-9:
                e_col = err_prev - err_prev.mean()
                e_col = e_col / max(float(np.linalg.norm(e_col)), 1e-12)
                R_curr = np.column_stack([R_anchors, e_col])

        max_kd = {0: max(CAP_D0_DIR[c] * 3, 700), 1: max(CAP_D1[c] * 3, 200), -1: max(CAP_DM1[c] * 3, 200)}
        max_kc = {0: max(CAP_D0_COMP[c] * 3, 500), 1: max(CAP_D1[c] * 2, 120), -1: max(CAP_DM1[c] * 2, 120)}

        def flush_dim(d: int):
            be, bv = buf[d]
            if not be:
                return
            V = np.vstack(bv)
            accs = fast_stump_acc_batch(V, y_tr)
            Wn = normalize_rows(V)
            corrs = np.abs(Wn @ R_curr).max(axis=1)
            counts_by_c[c] += len(be)
            if d == 0:
                counts_dim0_by_c[c] += len(be)
                if c >= 5:
                    hi = np.flatnonzero(accs >= CUTOFF_HIGH)
                    for i in hi:
                        e = be[i]
                        a = float(accs[i])
                        prev = top_hits_by_c[c].get(e)
                        if prev is None or a > prev:
                            top_hits_by_c[c][e] = a

            if c <= 1:
                for i in range(len(be)):
                    keep_dir[d].append((float(accs[i]), be[i], V[i]))
            else:
                kd = min(len(be), 140 if d == 0 else 50)
                idx_d = np.argpartition(-accs, kd - 1)[:kd] if len(be) > kd else np.arange(len(be))
                for i in idx_d:
                    keep_dir[d].append((float(accs[i]), be[i], V[i]))
                if (d == 0 and CAP_D0_COMP[c] > 0) or (d != 0 and (CAP_D1[c] if d == 1 else CAP_DM1[c]) > 0):
                    kc = min(len(be), 120 if d == 0 else 40)
                    idx_c = np.argpartition(-corrs, kc - 1)[:kc] if len(be) > kc else np.arange(len(be))
                    for i in idx_c:
                        keep_comp[d].append((float(corrs[i]), be[i], V[i]))
                if len(keep_dir[d]) > max_kd[d] * 2:
                    keep_dir[d].sort(key=lambda x: -x[0])
                    keep_dir[d] = keep_dir[d][:max_kd[d]]
                if len(keep_comp[d]) > max_kc[d] * 2:
                    keep_comp[d].sort(key=lambda x: -x[0])
                    keep_comp[d] = keep_comp[d][:max_kc[d]]
            buf[d] = ([], [])

        def emit(d: int, expr: str, v: np.ndarray):
            if d == 1 and CAP_D1[c] == 0:
                return
            if d == -1 and CAP_DM1[c] == 0:
                return
            # Strictly finite everywhere on train, no overflow
            if not np.all(np.isfinite(v)):
                return
            if float(np.max(np.abs(v))) > 1e9:
                return
            be, bv = buf[d]
            be.append(expr)
            bv.append(v)
            if len(be) >= BATCH:
                flush_dim(d)

        with np.errstate(all="ignore"):
            # 1) Unary functions on c-1 (log/exp/sqrt strictly on dim=0; abs on any dim)
            for ea, va, _ in beams[c - 1][0]:
                if float(va.min()) > 0.0:
                    emit(0, f"log({ea})", np.log(va))
                    emit(0, f"sqrt({ea})", np.sqrt(va))
                elif float(va.max()) < 0.0:
                    emit(0, f"log(-({ea}))", np.log(-va))
                    emit(0, f"sqrt(-({ea}))", np.sqrt(-va))
                emit(0, f"exp({ea})", np.exp(va))
                emit(0, f"exp(-({ea}))", np.exp(-va))
                if float(va.min()) < 0.0 < float(va.max()):
                    emit(0, f"abs({ea})", np.abs(va))
            for d in (-1, 1):
                for ea, va, _ in beams[c - 1][d]:
                    if float(va.min()) < 0.0 < float(va.max()):
                        emit(d, f"abs({ea})", np.abs(va))

            # 2) Binary ops on (ca, cb) with ca + cb = c - 1
            for ca in range(c):
                cb = c - 1 - ca
                if ca > cb:
                    continue
                for da in (-1, 0, 1):
                    la_full = beams[ca][da]
                    if not la_full:
                        continue
                    for db in (-1, 0, 1):
                        lb_full = beams[cb][db]
                        if not lb_full:
                            continue
                        same_bucket = (ca == cb and da == db)
                        if ca == cb and da > db:
                            continue

                        # Determine valid output dims for each op
                        can_addsub = (da == db)
                        d_mul = da + db
                        can_mul = (-1 <= d_mul <= 1)
                        d_div_ab = da - db
                        can_div_ab = (-1 <= d_div_ab <= 1)
                        d_div_ba = db - da
                        can_div_ba = (-1 <= d_div_ba <= 1) and (not same_bucket)
                        can_pow = (da == 0 and db == 0) and (cb <= 1 or (ca <= 1 and cb <= 2))
                        can_pow_rev = (da == 0 and db == 0) and (not same_bucket) and (ca <= 1 or (cb <= 1 and ca <= 2))

                        if not (can_addsub or can_mul or can_div_ab or can_div_ba or can_pow or can_pow_rev):
                            continue

                        # Cap pair counts on deep combinations
                        pair_cap = 55000 if (da == 0 and db == 0) else 25000
                        if c >= 4 and len(la_full) * len(lb_full) > pair_cap:
                            cap_a = min(len(la_full), 240 if ca <= 2 else 200)
                            cap_b = min(len(lb_full), max(60, pair_cap // max(cap_a, 1)))
                            la = la_full[:cap_a]
                            lb = lb_full[:cap_b]
                        else:
                            la = la_full
                            lb = lb_full

                        for i, (ea, va, _) in enumerate(la):
                            j0 = i if (same_bucket and la is lb) else 0
                            for j in range(j0, len(lb)):
                                eb, vb, _ = lb[j]
                                if can_addsub:
                                    emit(da, f"({ea}+{eb})", va + vb)
                                    emit(da, f"({ea}-{eb})", va - vb)
                                if can_mul:
                                    emit(d_mul, f"({ea}*{eb})", va * vb)
                                if can_div_ab:
                                    emit(d_div_ab, f"({ea}/{eb})", va / vb)
                                if can_div_ba and (not same_bucket or i != j):
                                    emit(d_div_ba, f"({eb}/{ea})", vb / va)
                                if can_pow:
                                    if float(va.min()) > 0.0:
                                        emit(0, f"({ea}**{eb})", np.power(va, vb))
                                        emit(0, f"({ea}**(-{eb}))", np.power(va, -vb))
                                if can_pow_rev and (not same_bucket or i != j):
                                    if float(vb.min()) > 0.0:
                                        emit(0, f"({eb}**{ea})", np.power(vb, va))
                                        emit(0, f"({eb}**(-{ea}))", np.power(vb, -va))

            # 3) Binary ops with integer constants 1..6 (complexity c = (c-2) + 1 + 1)
            if c >= 2:
                # dim=0 with constants
                for ea, va, _ in beams[c - 2][0][:240]:
                    for cs, cv in consts:
                        emit(0, f"({ea}+{cs})", va + cv)
                        emit(0, f"({ea}-{cs})", va - cv)
                        if cs != "1":
                            emit(0, f"({ea}*{cs})", va * cv)
                            emit(0, f"({ea}/{cs})", va / cv)
                            if int(cs) <= 3:
                                emit(0, f"({ea}**{cs})", np.power(va, cv))
                                emit(0, f"({ea}**(-{cs}))", np.power(va, -cv))
                        emit(0, f"({cs}/{ea})", cv / va)
                # dim=+/-1 with constants (multiplication/division only: e.g. 2*rB!)
                for d in (-1, 1):
                    for ea, va, _ in beams[c - 2][d][:60]:
                        for cs, cv in consts[:4]:  # 1, 2, 3, 4
                            if cs != "1":
                                emit(d, f"({ea}*{cs})", va * cv)
                                emit(d, f"({ea}/{cs})", va / cv)
                            emit(-d, f"({cs}/{ea})", cv / va)

            for d in (-1, 0, 1):
                flush_dim(d)

        # Build deduplicated beams[c][d]
        for d in (-1, 0, 1):
            keep_dir[d].sort(key=lambda x: -x[0])
            keep_comp[d].sort(key=lambda x: -x[0])
            cap_d = CAP_D0_DIR[c] if d == 0 else (CAP_D1[c] if d == 1 else CAP_DM1[c])
            cap_c = CAP_D0_COMP[c] if d == 0 else (CAP_D1[c] // 2 if d == 1 else CAP_DM1[c] // 2)
            if cap_d == 0:
                continue

            dir_list = []
            for acc, expr, v in keep_dir[d]:
                k = canon_subexpr_key(v, probe)
                if k is None or (d, k) in seen_vec:
                    continue
                seen_vec[(d, k)] = (c, expr)
                dir_list.append((expr, v, acc))
                if c > 1 and len(dir_list) >= cap_d:
                    break

            comp_list = []
            for _, expr, v in keep_comp[d]:
                if len(comp_list) >= cap_c:
                    break
                k = canon_subexpr_key(v, probe)
                if k is None or (d, k) in seen_vec:
                    continue
                seen_vec[(d, k)] = (c, expr)
                acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
                comp_list.append((expr, v, acc))

            # Interleave direct & complementary so pair caps preserve both!
            inter = []
            ia = ib = 0
            while ia < len(dir_list) or ib < len(comp_list):
                if ia < len(dir_list):
                    inter.append(dir_list[ia]); ia += 1
                if ia < len(dir_list):
                    inter.append(dir_list[ia]); ia += 1
                if ib < len(comp_list):
                    inter.append(comp_list[ib]); ib += 1
            beams[c][d] = inter

        best_d0 = max(beams[c][0], key=lambda x: x[2]) if beams[c][0] else ("", None, 0.0)
        print(
            f"c={c}: eval_all={counts_by_c[c]:7d} dim0={counts_dim0_by_c[c]:7d} "
            f"beam(d0={len(beams[c][0])}, d+1={len(beams[c][1])}, d-1={len(beams[c][-1])}) "
            f"best_tr={best_d0[2]:.4f} dt={time.time()-t_lvl:.1f}s expr={best_d0[0][:65]}"
        )

    # Evaluate train-only inner_cv, train_loao, train_loao_min on top distinct dim=0 survivors (c=5..8)
    print("\nEvaluating inner-CV & train-LOAO on top strictly dimensionless beam survivors (c=5..8)...")
    # Also verify numerical scale invariance (r -> 100*r) on every survivor!
    tr_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in tr_cols.items()}

    summary = {
        "engine": "dimless_beam_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_evaluated_all_by_c": counts_by_c,
        "n_evaluated_dim0_by_c": counts_dim0_by_c,
        "n_evaluated_by_c": {c: counts_dim0_by_c[c] for c in (5, 6, 7, 8)},
        "cutoff_train_acc": CUTOFF_HIGH,
        "survivors_by_c": {},
    }

    for cx in (5, 6, 7, 8):
        pool = dict(top_hits_by_c[cx])
        for e, v, acc in beams[cx][0]:
            if e not in pool or acc > pool[e]:
                pool[e] = acc
        items = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))
        distinct = []
        seen_bits = set()
        for expr, _ in items[:1500]:
            try:
                tree, real_cx, names = score.parse_expression(expr)
            except score.ExpressionError:
                continue
            if real_cx != cx or not (names <= set(score.TAU_INPUTS)):
                continue
            v_tr = score.evaluate(tree, tr_cols)
            if not np.all(np.isfinite(v_tr)):
                continue
            # Double-check exact scale invariance under A -> pm
            v_pm = score.evaluate(tree, tr_pm)
            if not np.all(np.isfinite(v_pm)):
                continue
            if float(np.max(np.abs(v_tr - v_pm))) > 1e-6 * (1.0 + float(np.max(np.abs(v_tr)))):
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
            if len(distinct) >= 200:
                break
        summary["survivors_by_c"][str(cx)] = distinct
        print(f"\nDimless Beam c={cx}: eval_dim0={counts_dim0_by_c[cx]}, distinct_survivors={len(distinct)}")
        for r in sorted(distinct, key=lambda x: (-x["inner_cv"], -x["train_acc"]))[:5]:
            print(f"  [icv]  tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")
        for r in sorted(distinct, key=lambda x: (-x["train_loao"], -x["train_loao_min"], -x["inner_cv"]))[:5]:
            print(f"  [loao] tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")
        for r in sorted(distinct, key=lambda x: (-x["train_loao_min"], -x["train_loao"], -x["inner_cv"]))[:3]:
            print(f"  [minA] tr={r['train_acc']:.4f}  icv={r['inner_cv']:.4f}  tr_loao={r['train_loao']:.4f} (min={r['train_loao_min']:.3f})  {r['expression']}")

    save_json(OUT_DIR / "dimless_beam_c5_8.json", summary)
    print(f"\nSaved to {OUT_DIR / 'dimless_beam_c5_8.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_dimless_beam()
