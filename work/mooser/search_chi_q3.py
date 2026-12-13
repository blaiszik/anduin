#!/usr/bin/env python3
"""Round 3 (Q3): Track A electronegativity (chi) search (c <= 8, strictly train=460).

Settles Pauling's Round 3 Q3 question quantitatively:
  Does adding Pauling electronegativity (chiA, chiB, chiX) to {rA, rB, rX, nA, nB, nX}
  within Track A (c <= 8, finite_only) beat bartel_tau (McNemar p < 0.05) or close the
  gap toward Bragg's Track B random-forest ceiling (cv 0.9348)?

Runs three complementary train-only searches (all strictly finite_only):
  1. Dimensionless tau9 templates (c=5..8, r -> 100*r invariant, must use >=1 chi input)
  2. Dimensionally-typed tau9 bottom-up beam (c=1..8, r -> 100*r invariant)
  3. Unrestricted tau9 bottom-up beam (c=1..8, includes A-dependent forms)
  4. Diagnostic benchmark (non-tau-class c=9..12): tau +/- g(chi) and mooser_rational_c7 +/- g(chi)
     to measure the ceiling of additive/multiplicative chi corrections on top of the best packing rules.

All selection operates strictly on train=460; frozen score.py runs ONCE on pre-registered winners.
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
CHI_NAMES = {"chiA", "chiB", "chiX"}


def verify_and_score_any_trackA(expr: str, cols: dict, tau_res: dict, max_c: int = 8) -> dict | None:
    """Validate Track A expression (radii+charges+electronegativity) via frozen score.py."""
    try:
        model = score.TrackA(expr)
    except score.ExpressionError:
        return None
    if model.complexity > max_c:
        return None
    res = score.run_protocols(model, cols)
    vs = score.compare(res, tau_res)
    # Check scale invariance (radii * 100)
    cols_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in cols.items()}
    v1 = score.evaluate(model.tree, cols)
    v2 = score.evaluate(model.tree, cols_pm)
    dimless = bool(
        np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))
        and float(np.max(np.abs(v1 - v2))) <= 1e-6 * (1.0 + float(np.max(np.abs(v1))))
    )
    return {
        "expression": model.expression,
        "complexity": model.complexity,
        "inputs": model.inputs,
        "dimensionless": dimless,
        "n_not_finite": res["n_not_finite"],
        "full": res["full"],
        "split": res["split"],
        "cv": res["cv"],
        "cv_lo": res["cv_lo"],
        "cv_hi": res["cv_hi"],
        "loao": res["loao"],
        "loao_by_anion": res["loao_by_anion"],
        "vs_tau": vs,
    }


def normalize_rows(V: np.ndarray) -> np.ndarray:
    W = np.clip(V, -1e6, 1e6)
    W = W - W.mean(axis=1, keepdims=True)
    norm = np.sqrt((W * W).sum(axis=1, keepdims=True))
    return np.where(norm > 1e-12, W / np.maximum(norm, 1e-12), 0.0)


def run_chi_templates(tr_cols: dict):
    """Part 1: Strictly dimensionless tau9 templates (c=5..8, must use at least one chi)."""
    y_tr = tr_cols["label"]
    t0 = time.time()

    def make_pool(exprs):
        out = []
        seen = set()
        for e in exprs:
            try:
                tree, cx, names = score.parse_expression(e)
            except score.ExpressionError:
                continue
            v = score.evaluate(tree, tr_cols)
            if not np.all(np.isfinite(v)):
                continue
            if e in seen:
                continue
            seen.add(e)
            out.append((e, cx, bool(names & CHI_NAMES), v))
        return out

    # Chi-containing dimensionless blocks (cx 0..4) — linear, nonlinear, ratios, products, ionic-covalent, charge-coupled!
    chi_exprs = [
        "chiA", "chiB", "chiX",
        "chiX-chiB", "chiX-chiA", "chiB-chiA", "chiA+chiB", "chiB+chiX", "chiA+chiX",
        "chiB/chiX", "chiA/chiX", "chiB/chiA", "chiX/chiB", "chiX/chiA", "chiA/chiB",
        "chiB*chiX", "chiA*chiB", "chiA*chiX",
        "log(chiB)", "log(chiX)", "log(chiA)", "sqrt(chiB)", "sqrt(chiX)", "exp(chiB)", "exp(-chiB)",
        "abs(chiB-chiA)", "abs(chiX-chiB)",
        "(chiX-chiB)**2", "(chiX-chiA)**2", "(chiB-chiA)**2", "chiB**2", "chiX**2",
        "(chiX-chiB)/chiX", "(chiX-chiA)/chiX", "(chiB-chiA)/chiX", "(chiX-chiB)/(chiX-chiA)",
        "log(chiX/chiB)", "log(chiB/chiA)", "sqrt(chiB/chiX)", "(chiB/chiX)**2",
        "nX*chiB", "nX*chiA", "nX*(chiX-chiB)", "nX*(chiB-chiA)", "nA*chiB", "nB*chiB",
        "chiB/nB", "chiB/nA", "chiA/nA", "chiX/nB", "(chiX-chiB)/nB", "(chiX-chiB)/nA",
        "(chiB-chiA)/nB", "nB*(chiX-chiB)", "nA*(chiX-chiB)", "nX*(chiB/chiX)",
        "(chiB/chiX)**(-nX)", "(chiB/chiA)**(-nX)", "chiB**(-nX)",
        "chiB*(rB/rX)", "chiB*(rX/rB)", "chiA*(rA/rX)", "(chiX-chiB)*(rB/rX)", "(chiX-chiB)*(rX/rB)",
        "chiB*(rB/(rA-rB))", "chiX*(rB/rX)", "(chiB-chiA)*(rB/rX)",
        "(chiB-2)**2", "abs(chiB-2)", "abs(chiB-1)", "(chiB-1)**2", "exp(-((chiX-chiB)**2))",
    ]
    chi_pool = make_pool(chi_exprs)

    # Strong dimensionless packing+charge cores (cx 1..7)
    core_exprs = [
        # Simple ratios (cx 1-3)
        "rX/rB", "rB/rX", "rA/rB", "(rA+rX)/rB", "(rA+rX)/(rB+rX)",
        "rB/(rA-rB)", "rA/(rA-rB)", "rX/(rA-rB)",
        "rX/rB + rB/(rA-rB)", "rX/rB + rX/(rA-rB)", "(rA+rX)/rB + rB/(rA-rB)",
        # Complexity 4-7 strong dimensionless packing+charge cores
        "rX/rB - nA/nB", "rX/rB + nX*(rB/rX)", "rX/rB + rB/rX",
        "rX/rB + (rB/(rA-rB))/(-nX)",
        "rX/rB - (nA - rX/(rA-rB))/nB",              # mooser_rational_c6 (c=6)
        "rX/rB - (nA - rA/(rA-rB))/nB",              # c=6
        "(rA+rX)/rB - (nA - rX/(rA-rB))",            # c=6
        "rX/rB + (rB/rX)*(nX + rB/(rA-rB))",         # mooser_rational_c7 (c=7)
        "rX/rB + (rB/rX)*(nX + rA/(rA-rB))",         # c=7
        "-nX - (rA/rB)*(rA/rX + rX/(rA-rB))",        # c=7
        "rX/rB + (rA/rB)/log(rA/rB)",                # c=6 (zach_tau_no_charge)
        "rX/rB - nA*(nA - rA/rB)",                   # c=5
        "rX/rB - nA*(nA - rA/(rA-rB))",              # c=6
        "rX/rB - nA*(nA - rB/(rA-rB))",              # c=6
        "rX/rB - nA*(nA - rX/(rA-rB))",              # c=6
        "rX/rB - nA*(nA - log(rA/rB))",              # c=6
        "rX/rB + nB*(nX + rB/(rA-rB))",              # c=6
        "rX/rB + (nX + rB/(rA-rB))/nB",              # c=6
        "(rA+rX)/rB + (nX + rX/(rA-rB))/nB",         # c=7
    ]
    core_pool = make_pool(core_exprs)

    # Also build factored 3-piece A +/- B*(C +/- D) where one of A,B,C,D uses chi!
    top_by_c: dict[int, dict[str, float]] = {5: {}, 6: {}, 7: {}, 8: {}}
    counts = {5: 0, 6: 0, 7: 0, 8: 0}
    buf_e, buf_c, buf_v = [], [], []
    BATCH = 4096
    CUTOFF = 0.890

    def flush():
        nonlocal buf_e, buf_c, buf_v
        if not buf_e:
            return
        V = np.vstack(buf_v)
        accs = fast_stump_acc_batch(V, y_tr)
        for e, cx, acc in zip(buf_e, buf_c, accs):
            counts[cx] += 1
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
        # (a) Core op Chi (cx 5..8)
        for ce, cc, _, cv in core_pool:
            for xe, xc, _, xv in chi_pool:
                cx = cc + xc + 1
                if 5 <= cx <= 8:
                    push(cx, f"({ce}+({xe}))", cv + xv)
                    push(cx, f"({ce}-({xe}))", cv - xv)
                    push(cx, f"({ce}*({xe}))", cv * xv)
                    push(cx, f"({ce}/({xe}))", cv / xv)
                # Core +/- w * Chi for simple dimensionless weights w (cx 0-1)
                for we, wc, _, wv in [
                    ("nA", 0, False, tr_cols["nA"]),
                    ("nB", 0, False, tr_cols["nB"]),
                    ("-nX", 0, False, -tr_cols["nX"]),
                    ("rB/rX", 1, False, tr_cols["rB"] / tr_cols["rX"]),
                    ("rX/rB", 1, False, tr_cols["rX"] / tr_cols["rB"]),
                    ("rA/rB", 1, False, tr_cols["rA"] / tr_cols["rB"]),
                    ("2", 1, False, np.full(tr_cols["n"], 2.0)),
                ]:
                    cx2 = cc + wc + xc + 2
                    if 5 <= cx2 <= 8:
                        push(cx2, f"({ce}+({we}*({xe})))", cv + wv * xv)
                        push(cx2, f"({ce}-({we}*({xe})))", cv - wv * xv)
                        push(cx2, f"({ce}+( ({xe})/{we} ))", cv + xv / wv)
                        push(cx2, f"({ce}-( ({xe})/{we} ))", cv - xv / wv)

        # (b) Replace charge terms in Bartel/Mooser skeletons with chi or chi-charge combos!
        # A +/- B*(C +/- D) where A in octahedral, D in U-shapes, and B or C uses chi
        A_sk = make_pool(["rX/rB", "(rA+rX)/rB", "(rA+rX)/(rB+rX)", "rX/rB + rB/rX"])
        D_sk = make_pool([
            "(rA/rB)/log(rA/rB)", "rB/(rA-rB)", "rA/(rA-rB)", "rX/(rA-rB)",
            "rA/rB + rB/(rA-rB)", "rA/rB", "log(rA/rB)",
        ])
        B_sk = make_pool([
            "nA", "nB", "-nX", "rB/rX", "rA/rB",
            "chiB", "chiA", "chiX", "chiX-chiB", "chiB/chiX", "chiB-chiA", "chiB/nB",
        ])
        C_sk = make_pool([
            "nA", "nB", "-nX", "1", "2", "3",
            "chiB", "chiA", "chiX", "chiX-chiB", "chiB/chiX", "chiB-chiA", "chiX-chiA", "chiB/nB", "chiX/chiB",
        ])
        for ae, ac, ac_chi, av in A_sk:
            for be, bc, bc_chi, bv in B_sk:
                for ce, cc, cc_chi, cv in C_sk:
                    if not (ac_chi or bc_chi or cc_chi):
                        continue
                    for de, dc, _, dv in D_sk:
                        cx = ac + bc + cc + dc + 3
                        if 5 <= cx <= 8:
                            cmu = cv - dv
                            cpu = cv + dv
                            push(cx, f"({ae}-({be}*({ce}-({de}))))", av - bv * cmu)
                            push(cx, f"({ae}+({be}*({ce}-({de}))))", av + bv * cmu)
                            push(cx, f"({ae}-({be}*({ce}+({de}))))", av - bv * cpu)
                            push(cx, f"({ae}+({be}*({ce}+({de}))))", av + bv * cpu)
                            push(cx, f"({ae}-( ({ce}-({de}))/{be} ))", av - cmu / bv)
                            push(cx, f"({ae}+( ({ce}-({de}))/{be} ))", av + cmu / bv)
        flush()

    print(f"Part 1 (Dimless chi templates) done in {time.time()-t0:.1f}s: counts={counts}, hits(>={CUTOFF})="
          f"{ {c: len(d) for c, d in top_by_c.items()} }")
    return top_by_c, counts, chi_pool


def run_tau9_beam(tr_cols: dict, dimensionless: bool):
    """Part 2/3: Bottom-up beam search over all 9 inputs {rA,rB,rX,nA,nB,nX,chiA,chiB,chiX}."""
    t0 = time.time()
    y_tr = tr_cols["label"]
    n_tr = tr_cols["n"]
    probe = np.linspace(0, n_tr - 1, 16, dtype=int)

    # Residual targets anchored on tau and mooser_rational_c7 (strictly on train=460!)
    # Specifically focuses the beam on compounds that radii+charges ALONE miss!
    res_list = [y_tr.astype(float)]
    for expr in [
        "rX/rB",
        "rX/rB + (rB/rX)*(nX + rB/(rA - rB))",
        "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))",
    ]:
        m = score.TrackA(expr)
        v = score.evaluate(m.tree, tr_cols)
        pred = score.apply_stump(v, *score.fit_stump(v, y_tr)).astype(float)
        err = y_tr.astype(float) - pred
        if np.linalg.norm(err) > 1e-9:
            res_list.append(err)
    R = np.vstack(res_list).T
    R = R - R.mean(axis=0, keepdims=True)
    R = R / np.maximum(np.linalg.norm(R, axis=0, keepdims=True), 1e-12)

    seen_vec = {}
    dims = (-1, 0, 1) if dimensionless else (0,)
    beams: dict[int, dict[int, list[tuple[str, np.ndarray, float, bool]]]] = {
        c: {d: [] for d in dims} for c in range(9)
    }
    counts = {c: 0 for c in range(9)}
    top_chi_hits: dict[int, dict[str, float]] = {5: {}, 6: {}, 7: {}, 8: {}}

    for name in score.NUMERIC:
        v = tr_cols[name].astype(float)
        d = 1 if (dimensionless and name in ("rA", "rB", "rX")) else 0
        has_chi = name in CHI_NAMES
        k = canon_subexpr_key(v, probe)
        seen_vec[(d, k)] = (0, name)
        acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
        beams[0][d].append((name, v, acc, has_chi))
    counts[0] = 9

    CAP_D0 = {1: 220, 2: 260, 3: 240, 4: 220, 5: 200, 6: 200, 7: 200, 8: 250}
    CAP_COMP = {1: 0, 2: 120, 3: 140, 4: 140, 5: 120, 6: 100, 7: 100, 8: 0}
    CAP_D1 = {1: 50, 2: 60, 3: 50, 4: 40, 5: 30, 6: 20, 7: 0, 8: 0}
    CUTOFF = 0.890

    for c in range(1, 9):
        buf = {d: ([], [], []) for d in dims}
        keep_dir = {d: [] for d in dims}
        keep_comp = {d: [] for d in dims}
        BATCH = 4096

        def flush_d(d: int):
            be, bv, bchi = buf[d]
            if not be:
                return
            V = np.vstack(bv)
            accs = fast_stump_acc_batch(V, y_tr)
            corrs = np.abs(normalize_rows(V) @ R).max(axis=1)
            counts[c] += len(be)
            if d == 0 and c >= 5:
                hi = np.flatnonzero(accs >= CUTOFF)
                for i in hi:
                    if bchi[i]:
                        e = be[i]
                        a = float(accs[i])
                        if e not in top_chi_hits[c] or a > top_chi_hits[c][e]:
                            top_chi_hits[c][e] = a
            if c <= 1:
                for i in range(len(be)):
                    keep_dir[d].append((float(accs[i]), be[i], V[i], bchi[i]))
            else:
                kd = min(len(be), 100 if d == 0 else 30)
                idx_d = np.argpartition(-accs, kd - 1)[:kd] if len(be) > kd else np.arange(len(be))
                for i in idx_d:
                    keep_dir[d].append((float(accs[i]), be[i], V[i], bchi[i]))
                if d == 0 and CAP_COMP[c] > 0:
                    kc = min(len(be), 90)
                    idx_c = np.argpartition(-corrs, kc - 1)[:kc] if len(be) > kc else np.arange(len(be))
                    for i in idx_c:
                        keep_comp[d].append((float(corrs[i]), be[i], V[i], bchi[i]))
                if len(keep_dir[d]) > 800:
                    keep_dir[d].sort(key=lambda x: -x[0])
                    keep_dir[d] = keep_dir[d][:500]
                if len(keep_comp[d]) > 600:
                    keep_comp[d].sort(key=lambda x: -x[0])
                    keep_comp[d] = keep_comp[d][:350]
            buf[d] = ([], [], [])

        def emit(d: int, expr: str, v: np.ndarray, has_chi: bool):
            if d != 0 and CAP_D1[c] == 0:
                return
            if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > 1e8:
                return
            be, bv, bchi = buf[d]
            be.append(expr); bv.append(v); bchi.append(has_chi)
            if len(be) >= BATCH:
                flush_d(d)

        with np.errstate(all="ignore"):
            for ea, va, _, ha in beams[c - 1][0]:
                if float(va.min()) > 0.0:
                    emit(0, f"log({ea})", np.log(va), ha)
                    emit(0, f"sqrt({ea})", np.sqrt(va), ha)
                emit(0, f"exp({ea})", np.exp(va), ha)
                emit(0, f"exp(-({ea}))", np.exp(-va), ha)
                if float(va.min()) < 0.0 < float(va.max()):
                    emit(0, f"abs({ea})", np.abs(va), ha)

            for ca in range(c):
                cb = c - 1 - ca
                if ca > cb:
                    continue
                for da in dims:
                    la_f = beams[ca][da]
                    if not la_f:
                        continue
                    for db in dims:
                        lb_f = beams[cb][db]
                        if not lb_f or (ca == cb and da > db):
                            continue
                        same = (ca == cb and da == db)
                        can_add = (da == db) if dimensionless else True
                        d_mul = (da + db) if dimensionless else 0
                        can_mul = (-1 <= d_mul <= 1) if dimensionless else True
                        d_dab = (da - db) if dimensionless else 0
                        can_dab = (-1 <= d_dab <= 1) if dimensionless else True
                        d_dba = (db - da) if dimensionless else 0
                        can_dba = ((-1 <= d_dba <= 1) if dimensionless else True) and not same
                        can_pow = (da == 0 and db == 0) and (cb <= 1 or (ca <= 1 and cb <= 2))
                        can_pow_r = (da == 0 and db == 0) and not same and (ca <= 1 or (cb <= 1 and ca <= 2))

                        cap = 35000 if (da == 0 and db == 0) else 12000
                        if c >= 4 and len(la_f) * len(lb_f) > cap:
                            ka = min(len(la_f), 180)
                            kb = min(len(lb_f), max(50, cap // max(ka, 1)))
                            la, lb = la_f[:ka], lb_f[:kb]
                        else:
                            la, lb = la_f, lb_f

                        for i, (ea, va, _, ha) in enumerate(la):
                            j0 = i if (same and la is lb) else 0
                            for j in range(j0, len(lb)):
                                eb, vb, _, hb = lb[j]
                                h = ha or hb
                                if can_add:
                                    emit(da, f"({ea}+{eb})", va + vb, h)
                                    emit(da, f"({ea}-{eb})", va - vb, h)
                                if can_mul:
                                    emit(d_mul, f"({ea}*{eb})", va * vb, h)
                                if can_dab:
                                    emit(d_dab, f"({ea}/{eb})", va / vb, h)
                                if can_dba and (not same or i != j):
                                    emit(d_dba, f"({eb}/{ea})", vb / va, h)
                                if can_pow and float(va.min()) > 0.0:
                                    emit(0, f"({ea}**{eb})", np.power(va, vb), h)
                                    emit(0, f"({ea}**(-{eb}))", np.power(va, -vb), h)
                                if can_pow_r and (not same or i != j) and float(vb.min()) > 0.0:
                                    emit(0, f"({eb}**{ea})", np.power(vb, va), h)
                                    emit(0, f"({eb}**(-{ea}))", np.power(vb, -va), h)

            for d in dims:
                flush_d(d)

        for d in dims:
            keep_dir[d].sort(key=lambda x: -x[0])
            keep_comp[d].sort(key=lambda x: -x[0])
            cd = CAP_D0[c] if d == 0 else CAP_D1[c]
            cc = CAP_COMP[c] if d == 0 else 0
            if cd == 0:
                continue
            dl = []
            for acc, expr, v, h in keep_dir[d]:
                k = canon_subexpr_key(v, probe)
                if k is None or (d, k) in seen_vec:
                    continue
                seen_vec[(d, k)] = (c, expr)
                dl.append((expr, v, acc, h))
                if c > 1 and len(dl) >= cd:
                    break
            cl = []
            for _, expr, v, h in keep_comp[d]:
                if len(cl) >= cc:
                    break
                k = canon_subexpr_key(v, probe)
                if k is None or (d, k) in seen_vec:
                    continue
                seen_vec[(d, k)] = (c, expr)
                acc = float(fast_stump_acc_batch(v[None, :], y_tr)[0])
                cl.append((expr, v, acc, h))
            inter = []
            ia = ib = 0
            while ia < len(dl) or ib < len(cl):
                if ia < len(dl): inter.append(dl[ia]); ia += 1
                if ia < len(dl): inter.append(dl[ia]); ia += 1
                if ib < len(cl): inter.append(cl[ib]); ib += 1
            beams[c][d] = inter

    tag = "dimless" if dimensionless else "unrestricted"
    print(f"Tau9 {tag} beam done in {time.time()-t0:.1f}s: counts_c5_8={ {c: counts[c] for c in (5,6,7,8)} }, "
          f"chi_hits(>={CUTOFF})={ {c: len(top_chi_hits[c]) for c in (5,6,7,8)} }")
    return top_chi_hits, {c: counts[c] for c in (5, 6, 7, 8)}


def main():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)
    tau_res = score.run_protocols(score.load_entry(score.ROOT / "entries" / "bartel_tau")[1], cols)

    # 1. Dimless chi templates (c=5..8)
    tmpl_hits, tmpl_counts, chi_pool = run_chi_templates(tr_cols)

    # 2. Dimless tau9 beam (c=5..8)
    dbeam_hits, dbeam_counts = run_tau9_beam(tr_cols, dimensionless=True)

    # 3. Unrestricted tau9 beam (c=5..8)
    ubeam_hits, ubeam_counts = run_tau9_beam(tr_cols, dimensionless=False)

    # 4. Diagnostic non-tau-class benchmark: bartel_tau +/- g(chi) (c=9..12) on train=460!
    print("\n--- Diagnostic (c=9..12): Can ANY one-line chi perturbation of tau or mooser_rational_c7 beat tau (p<0.05)? ---")
    diag_anchors = [
        ("tau", "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))"),
        ("m7", "rX/rB + (rB/rX)*(nX + rB/(rA - rB))"),
        ("m8", "(rA + rX)/rB + (rB/rX)*(nX + rX/(rA - rB))"),
    ]
    diag_best = {}
    with np.errstate(all="ignore"):
        for aname, aexpr in diag_anchors:
            atree, acx, _ = score.parse_expression(aexpr)
            av = score.evaluate(atree, tr_cols)
            cands, vecs = [], []
            for xe, xc, _, xv in chi_pool:
                for op, v in (("+", av + xv), ("-", av - xv), ("*", av * xv), ("/", av / xv)):
                    if np.all(np.isfinite(v)):
                        cands.append(f"({aexpr}){op}({xe})")
                        vecs.append(v)
            V = np.vstack(vecs)
            accs = fast_stump_acc_batch(V, y_tr)
            top_idx = np.argsort(-accs)[:10]
            # Pick #1 by inner_cv on train=460
            best_icv = None
            for i in top_idx:
                m = eval_train_inner_metrics(V[i], tr_cols, inner_folds)
                cand = (m["inner_cv"], m["train_acc"], m["train_loao"], cands[i])
                if best_icv is None or cand > best_icv:
                    best_icv = cand
            ev = verify_and_score_any_trackA(best_icv[3], cols, tau_res, max_c=14)
            diag_best[aname] = ev
            vs = ev["vs_tau"]
            print(f"  [{aname}+chi] c={ev['complexity']} tr={best_icv[1]:.4f} icv={best_icv[0]:.4f} -> "
                  f"full={ev['full']:.4f} split={ev['split']:.4f} cv={ev['cv']:.4f} ({ev['cv_lo']:.3f}-{ev['cv_hi']:.3f}) "
                  f"loao={ev['loao']:.4f} vs_tau=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.3f})\n"
                  f"    expr: {ev['expression']}")

    # Evaluate pre-registered c<=8 chi winners (strictly train=460 -> frozen score.py ONCE)
    print("\n" + "=" * 88)
    print("PRE-REGISTERED TRAIN-ONLY CHI WINNERS (c <= 8, must use >=1 chi, finite_only)")
    print("=" * 88)

    # Merge dimless (tmpl + dbeam) and unrestricted (tmpl + dbeam + ubeam)
    tr_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in tr_cols.items()}

    def eval_pool(name_tag: str, hit_dicts: list[dict[int, dict[str, float]]], require_dimless: bool):
        merged = {}
        for hd in hit_dicts:
            for c in (5, 6, 7, 8):
                for e, a in hd[c].items():
                    if e not in merged or a > merged[e]:
                        merged[e] = a
        items = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
        survivors = []
        seen_bits = set()
        for expr, _ in items[:1200]:
            try:
                tree, cx, names = score.parse_expression(expr)
            except score.ExpressionError:
                continue
            if cx > 8 or not (names & CHI_NAMES):
                continue
            v_tr = score.evaluate(tree, tr_cols)
            if not np.all(np.isfinite(v_tr)):
                continue
            if require_dimless:
                v_pm = score.evaluate(tree, tr_pm)
                if not np.all(np.isfinite(v_pm)) or float(np.max(np.abs(v_tr - v_pm))) > 1e-6 * (1.0 + float(np.max(np.abs(v_tr)))):
                    continue
            m = eval_train_inner_metrics(v_tr, tr_cols, inner_folds)
            if m["train_pred_bits"] in seen_bits:
                continue
            seen_bits.add(m["train_pred_bits"])
            survivors.append({
                "expression": expr, "complexity": cx,
                "train_acc": m["train_acc"], "inner_cv": m["inner_cv"],
                "train_loao": m["train_loao"], "train_loao_min": m["train_loao_min"],
            })
            if len(survivors) >= 150:
                break
        print(f"\n[{name_tag}] total_hits={len(merged)}, distinct_train_survivors={len(survivors)}")
        res_out = {"n_hits": len(merged), "n_distinct_survivors": len(survivors), "picks": {}}
        if not survivors:
            return res_out
        elig = [r for r in survivors if r["inner_cv"] >= 0.895] or survivors
        picks = {
            "best_icv": max(survivors, key=lambda r: (r["inner_cv"], r["train_acc"], r["train_loao"])),
            "best_trloao": max(elig, key=lambda r: (r["train_loao"], r["train_loao_min"], r["inner_cv"])),
        }
        for ptag, r in picks.items():
            ev = verify_and_score_any_trackA(r["expression"], cols, tau_res, max_c=8)
            if ev is None:
                continue
            ev["train_acc"] = r["train_acc"]
            ev["inner_cv"] = r["inner_cv"]
            ev["train_loao"] = r["train_loao"]
            res_out["picks"][ptag] = ev
            vs = ev["vs_tau"]
            an = " ".join(f"{a}={ev['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
            print(
                f"  [{ptag:12s}] c={ev['complexity']} dim={ev['dimensionless']} tr={r['train_acc']:.4f} icv={r['inner_cv']:.4f} "
                f"-> full={ev['full']:.4f} split={ev['split']:.4f} cv={ev['cv']:.4f} ({ev['cv_lo']:.3f}-{ev['cv_hi']:.3f}) "
                f"loao={ev['loao']:.4f} vs_tau=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.3f})\n"
                f"      anions: {an}\n      expr:   {ev['expression']}"
            )
        return res_out

    res_dim = eval_pool("DIMLESS_CHI_c5_8", [tmpl_hits, dbeam_hits], require_dimless=True)
    res_all = eval_pool("UNRESTRICTED_CHI_c5_8", [tmpl_hits, dbeam_hits, ubeam_hits], require_dimless=False)

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": {
            "dimless_templates": tmpl_counts,
            "dimless_beam": dbeam_counts,
            "unrestricted_beam": ubeam_counts,
            "total_c5_8": int(sum(tmpl_counts.values()) + sum(dbeam_counts.values()) + sum(ubeam_counts.values())),
        },
        "dimless_chi_c5_8": res_dim,
        "unrestricted_chi_c5_8": res_all,
        "diagnostic_perturb_c9_12": diag_best,
    }
    save_json(OUT_DIR / "chi_q3_summary.json", out)
    print(f"\nSaved to {OUT_DIR / 'chi_q3_summary.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
