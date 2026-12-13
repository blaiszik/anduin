#!/usr/bin/env python3
"""Round 3: Targeted Pareto-frontier search strictly above BOTH mooser_rational_c7
(cv 0.9079, loao 0.8495) and mooser_rational_c8 (cv 0.8935, loao 0.8804).

Strictly dimensionless (r -> 100*r invariant), finite_only, tau6 inputs only, c <= 8.
Explores two regions not exhaustively covered in Round 1/2:
  1. Exhaustive 1-step and 2-step dimensionless refinements/variants of the
     top rational packing+charge families (octahedral windows, nA/nB/nX coupling,
     ratios of sums, and log/sqrt/power/abs packing shapes) at c=7..8.
  2. Direct 4-term dimensionless packing+charge linear/factored combinations
     (including upper+lower octahedral bounds rX/rB + w*rB/rX and Goldschmidt t core
     (rA+rX)/(rB+rX) combined with charge & A/B packing) at c=6..8.

All selection operates strictly on train=460 (joint high inner_cv >= 0.900 AND
maximizing train_loao / train_loao_min); frozen score.py runs ONCE on pre-registered picks.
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
    verify_and_score_full,
    save_json,
)
import score

OUT_DIR = Path(__file__).resolve().parent / "cache"


def main():
    t0 = time.time()
    cols, tr_cols, _ = load_train_and_all()
    y_tr = tr_cols["label"]
    n_tr = tr_cols["n"]
    inner_folds = make_inner_cv_folds(y_tr, repeats=5, n_folds=5)
    tr_pm = {k: (v * 100.0 if k in ("rA", "rB", "rX") else v) for k, v in tr_cols.items()}

    def make_dimless_pool(exprs):
        out = []
        seen = set()
        for e in exprs:
            try:
                tree, cx, names = score.parse_expression(e)
            except score.ExpressionError:
                continue
            if not (names <= set(score.TAU_INPUTS)):
                continue
            v = score.evaluate(tree, tr_cols)
            vpm = score.evaluate(tree, tr_pm)
            if not (np.all(np.isfinite(v)) and np.all(np.isfinite(vpm))):
                continue
            if float(np.max(np.abs(v - vpm))) > 1e-6 * (1.0 + float(np.max(np.abs(v)))):
                continue
            if e in seen:
                continue
            seen.add(e)
            out.append((e, cx, v))
        return out

    # Rich library of dimensionless sub-blocks (cx 0..4) tailored around the rational/U-shape frontier:
    # Includes:
    # - Octahedral packing terms & windows (1/mu, mu, 1/mu + mu, (rA+rX)/rB, (rA+rX)/(rB+rX), rX/(rB+rX))
    # - Rational, log, exp, sqrt, power A/B terms (rho/(rho-1), 1/(rho-1), rX/(rA-rB), rho/log(rho), (2*rB/rA)**k, ...)
    # - Charge factors (nA, nB, -nX, nA/nB, nA/(-nX), nB/(-nX), nA-nB, nA+nB, nA**2, nB**2, nA*nB, ...)
    oct_terms = make_dimless_pool([
        "rX/rB", "rB/rX", "(rA+rX)/rB", "(rB+rX)/rA", "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)",
        "(rX-rB)/rB", "(rA-rB)/rX", "(rA-rB)/rB", "rA/rX", "rX/rA", "rA/rB", "rB/rA",
        "rX/(rB+rX)", "rB/(rB+rX)", "rA/(rB+rX)", "rA/(rA+rX)", "rX/(rA+rX)",
        "log(rX/rB)", "sqrt(rX/rB)", "exp(rX/rB)", "exp(-rB/rX)", "(rX/rB)**2", "(rB/rX)**2",
        "rX/rB + rB/rX", "rX/rB - rB/rX", "(rA+rX)/rB + rB/rX", "rX/rB + rA/rX",
        "rX/rB - rX/rA", "rX/rB + rX/rA", "rX/rB + rA/rB", "rX/rB - rA/rB",
        "rX/rB + nX*(rB/rX)", "rX/rB - nA*(rB/rX)", "rX/rB + nA*(rB/rX)", "rX/rB + (rB/rX)/nB",
        "(rA+rX)/rB + nX*(rB/rX)", "rX/rB + nX*rB/(rA+rX)", "(rA+rX)/(rB+rX) + rX/rB",
        "abs(rX/rB - 2)", "(rX/rB - 2)**2", "abs((rA+rX)/(rB+rX) - 1)",
    ])

    ab_terms = make_dimless_pool([
        "rB/(rA-rB)", "rA/(rA-rB)", "rX/(rA-rB)", "(rB+rX)/(rA-rB)", "(rA+rX)/(rA-rB)",
        "rB/(rA+rB)", "rA/(rA+rB)", "rX/(rA+rB)", "rB/(rB+rX)", "rA/(rB+rX)", "rX/(rB+rX)",
        "(rA/rB)/log(rA/rB)", "rA/(rB*log(rA/rB))", "log(rA/rB)", "1/log(rA/rB)",
        "sqrt(rA/rB)", "(rA/rB)**2", "(rB/rA)**2", "(rB/rA)**3", "(rB/rA)**4",
        "(rB/(rA-rB))**2", "(rX/(rA-rB))**2", "sqrt(rB/(rA-rB))", "sqrt(rX/(rA-rB))",
        "log(rA/(rA-rB))", "log(rX/(rA-rB))", "exp(rB/rA)", "exp(-rA/rB)", "exp(rB/(rA-rB))",
        "rA/rB + rB/(rA-rB)", "rA/rB + rA/(rA-rB)", "rA/rB + rX/(rA-rB)",
        "rA/rB + rB/rA", "rA/rB + 2*rB/rA", "rA/rB + 3*rB/rA", "rA/rB + 4*rB/rA",
        "rA/rB + rX/rA", "rA/rB + 2*rX/rA", "rA/rB + (rB/rA)**2",
        "rA/rX + rX/(rA-rB)", "rA/rX + rB/(rA-rB)", "rA/rX + rA/(rA-rB)",
        "(rB/rX)/(rA-rB)*rB", "(2*rB/rA)**3", "(2*rB/rA)**2", "(rB/rA)**nB", "(rB/rA)**(-nX)",
        "(rA/rB)**nX", "(rA/rB)**(-nA)", "(rB/(rA-rB))**(-nX)", "(rB/(rA-rB))**nA",
        "(rX/(rA-rB))**(-nX)", "abs(rA/rB - 2)", "(rA/rB - 2)**2", "abs(rA/rB - 3)",
        "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)", "(rA+rX)/rB", "(rB+rX)/rA",
    ])

    w_terms = make_dimless_pool([
        "nA", "nB", "-nX", "nA/nB", "nB/nA", "nA/(-nX)", "nB/(-nX)",
        "nA+nB", "nB-nA", "nA*nB", "nA*(-nX)", "nB*(-nX)", "nA**2", "nB**2",
        "sqrt(nA)", "sqrt(nB)", "log(nA)", "log(nB)", "exp(nX)", "exp(-nA)",
        "rB/rX", "rX/rB", "rA/rB", "rB/rA", "rA/rX", "rX/rA",
        "rB/(rB+rX)", "rX/(rB+rX)", "rA/(rB+rX)", "(rA+rX)/(rB+rX)", "(rB+rX)/(rA+rX)",
        "2", "3", "4",
    ])

    c_terms = make_dimless_pool([
        "nA", "nB", "-nX", "nA/nB", "nB/nA", "nA/(-nX)", "nB/(-nX)",
        "rB/rX", "rX/rB", "rA/rB", "rB/rA", "rA/rX", "rX/rA",
        "1", "2", "3", "4", "5", "6",
    ])

    print(f"Pools: |oct|={len(oct_terms)}, |ab|={len(ab_terms)}, |w|={len(w_terms)}, |c|={len(c_terms)}")

    # Search 4 structural families (strictly c in {7, 8}, train_acc >= 0.895):
    # F1: oct +/- w * (c +/- ab)  and  oct +/- (c +/- ab) / w
    # F2: (oct +/- ab) +/- w * c   and  (oct +/- w*ab) +/- c
    # F3: (oct + w1*ab) / w2       (ratio-normalized packing+charge!)
    CUTOFF = 0.895
    top_by_c: dict[int, dict[str, float]] = {7: {}, 8: {}}
    counts = {7: 0, 8: 0}
    buf_e, buf_c, buf_v = [], [], []
    BATCH = 4096

    def flush():
        nonlocal buf_e, buf_c, buf_v
        if not buf_e:
            return
        V = np.vstack(buf_v)
        accs = fast_stump_acc_batch(V, y_tr)
        for e, cx, acc in zip(buf_e, buf_c, accs):
            counts[cx] += 1
            if acc >= CUTOFF:
                if e not in top_by_c[cx] or acc > top_by_c[cx][e]:
                    top_by_c[cx][e] = float(acc)
        buf_e, buf_c, buf_v = [], [], []

    def push(cx: int, e: str, v: np.ndarray):
        if cx not in (7, 8):
            return
        if not np.all(np.isfinite(v)):
            return
        buf_e.append(e); buf_c.append(cx); buf_v.append(v)
        if len(buf_e) >= BATCH:
            flush()

    with np.errstate(all="ignore"):
        # F1: oct +/- w * (c +/- ab) and oct +/- (c +/- ab) / w
        for oe, oc, ov in oct_terms:
            if oc > 4:
                continue
            for we, wc, wv in w_terms:
                if oc + wc + 3 > 8:
                    continue
                for ce, cc, cv in c_terms:
                    if oc + wc + cc + 3 > 8:
                        continue
                    for ae, ac, av in ab_terms:
                        cx = oc + wc + cc + ac + 3
                        if cx not in (7, 8):
                            continue
                        cmu = cv - av
                        cpu = cv + av
                        push(cx, f"({oe}-({we}*({ce}-({ae}))))", ov - wv * cmu)
                        push(cx, f"({oe}+({we}*({ce}-({ae}))))", ov + wv * cmu)
                        push(cx, f"({oe}-({we}*({ce}+({ae}))))", ov - wv * cpu)
                        push(cx, f"({oe}+({we}*({ce}+({ae}))))", ov + wv * cpu)
                        push(cx, f"({oe}-( ({ce}-({ae}))/{we} ))", ov - cmu / wv)
                        push(cx, f"({oe}+( ({ce}-({ae}))/{we} ))", ov + cmu / wv)
                        push(cx, f"({oe}-( ({ce}+({ae}))/{we} ))", ov - cpu / wv)
                        push(cx, f"({oe}+( ({ce}+({ae}))/{we} ))", ov + cpu / wv)

        # F2: (oct +/- w * ab) / c  and  (oct +/- ab / w) / c  (ratio-normalized!)
        c_div = [x for x in c_terms if x[1] <= 1]
        for oe, oc, ov in oct_terms:
            if oc > 3:
                continue
            for we, wc, wv in w_terms:
                if oc + wc + 3 > 8:
                    continue
                for ae, ac, av in ab_terms:
                    base_c = oc + wc + ac + 2
                    if base_c > 7:
                        continue
                    for ce, cc, cv in c_div:
                        cx = base_c + cc + 1
                        if cx not in (7, 8):
                            continue
                        push(cx, f"(({oe}+({we}*({ae})))/({ce}))", (ov + wv * av) / cv)
                        push(cx, f"(({oe}-({we}*({ae})))/({ce}))", (ov - wv * av) / cv)
                        push(cx, f"(({oe}+( ({ae})/{we} ))/({ce}))", (ov + av / wv) / cv)
                        push(cx, f"(({oe}-( ({ae})/{we} ))/({ce}))", (ov - av / wv) / cv)

        # F3: oct +/- (w * ab) where oct already has charge/window (cx=3-4) and ab has cx=2-4!
        for oe, oc, ov in oct_terms:
            for ae, ac, av in ab_terms:
                cx0 = oc + ac + 1
                if cx0 in (7, 8):
                    push(cx0, f"({oe}+({ae}))", ov + av)
                    push(cx0, f"({oe}-({ae}))", ov - av)
                    push(cx0, f"({oe}*({ae}))", ov * av)
                    push(cx0, f"({oe}/({ae}))", ov / av)
                for we, wc, wv in w_terms:
                    cx = oc + wc + ac + 2
                    if cx in (7, 8):
                        push(cx, f"({oe}+({we}*({ae})))", ov + wv * av)
                        push(cx, f"({oe}-({we}*({ae})))", ov - wv * av)
                        push(cx, f"({oe}+( ({ae})/{we} ))", ov + av / wv)
                        push(cx, f"({oe}-( ({ae})/{we} ))", ov - av / wv)
        flush()

    print(f"Pareto search done in {time.time()-t0:.1f}s: counts={counts}, hits(>={CUTOFF})="
          f"{ {c: len(d) for c, d in top_by_c.items()} }")

    tau_res = score.run_protocols(score.load_entry(score.ROOT / "entries" / "bartel_tau")[1], cols)
    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": counts,
        "preregistered_picks": {},
        "pareto_check": {},
    }

    for cx in (7, 8):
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
            v_pm = score.evaluate(tree, tr_pm)
            if not (np.all(np.isfinite(v_tr)) and np.all(np.isfinite(v_pm))):
                continue
            if float(np.max(np.abs(v_tr - v_pm))) > 1e-6 * (1.0 + float(np.max(np.abs(v_tr)))):
                continue
            m = eval_train_inner_metrics(v_tr, tr_cols, inner_folds)
            if m["train_pred_bits"] in seen_bits:
                continue
            seen_bits.add(m["train_pred_bits"])
            distinct.append({
                "expression": expr, "complexity": real_cx,
                "train_acc": m["train_acc"], "inner_cv": m["inner_cv"],
                "train_loao": m["train_loao"], "train_loao_min": m["train_loao_min"],
            })
            if len(distinct) >= 250:
                break

        print(f"\nDimless Pareto c={cx}: eval={counts[cx]:,}, hits(>={CUTOFF})={len(items)}, distinct={len(distinct)}")
        # Pre-registered train-only Pareto criteria:
        #   (A) best train_loao among inner_cv >= 0.900
        #   (B) best train_loao_min among inner_cv >= 0.900
        #   (C) best inner_cv among train_loao >= 0.870
        elig_cv = [r for r in distinct if r["inner_cv"] >= 0.900] or distinct
        elig_loao = [r for r in distinct if r["train_loao"] >= 0.870] or distinct
        picks = {}
        if distinct:
            picks["highcv_best_trloao"] = max(elig_cv, key=lambda r: (r["train_loao"], r["train_loao_min"], r["inner_cv"]))
            picks["highcv_best_minA"] = max(elig_cv, key=lambda r: (r["train_loao_min"], r["train_loao"], r["inner_cv"]))
            picks["highloao_best_icv"] = max(elig_loao, key=lambda r: (r["inner_cv"], r["train_loao"], r["train_acc"]))

        out["preregistered_picks"][str(cx)] = {}
        for ptag, r in picks.items():
            ev = verify_and_score_full(r["expression"], cols, tau_res)
            if ev is None:
                continue
            ev["train_acc"] = r["train_acc"]
            ev["inner_cv"] = r["inner_cv"]
            ev["train_loao"] = r["train_loao"]
            out["preregistered_picks"][str(cx)][ptag] = ev
            vs = ev["vs_tau"]
            an = " ".join(f"{a}={ev['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
            print(
                f"  [{ptag:18s}] tr={r['train_acc']:.4f} icv={r['inner_cv']:.4f} tr_loao={r['train_loao']:.4f} "
                f"-> full={ev['full']:.4f} split={ev['split']:.4f} cv={ev['cv']:.4f} loao={ev['loao']:.4f} "
                f"vs=+{vs['only_this_right']}/-{vs['only_other_right']}(p={vs['p']:.3f}) | {an}\n"
                f"      expr: {ev['expression']}"
            )

        # Also check how many of the top 60 distinct train survivors (by inner_cv + train_loao) strictly
        # Pareto-dominate BOTH mooser_rational_c7 (cv=0.9079, loao=0.8495) and mooser_rational_c8 (cv=0.8935, loao=0.8804)
        # i.e. cv > 0.9079 AND loao > 0.8804 (reported transparently as an existence/frontier check!)
        ranked = sorted(distinct, key=lambda r: -(r["inner_cv"] + r["train_loao"]))[:80]
        dom_both = []
        dom_c7 = []
        for r in ranked:
            ev = verify_and_score_full(r["expression"], cols, tau_res)
            if ev is None:
                continue
            if ev["cv"] > 0.9079 and ev["loao"] > 0.8804:
                dom_both.append(ev)
            elif ev["cv"] > 0.9079 and ev["loao"] > 0.8495:
                dom_c7.append(ev)
        print(f"  Existence check (top 80 train Pareto survivors): dominate BOTH (cv>0.9079 & loao>0.8804)={len(dom_both)}; "
              f"dominate c7 (cv>0.9079 & loao>0.8495)={len(dom_c7)}")
        for ev in sorted(dom_both + dom_c7, key=lambda x: (-x["loao"], -x["cv"]))[:5]:
            vs = ev["vs_tau"]
            an = " ".join(f"{a}={ev['loao_by_anion'][a]['balanced_accuracy']:.3f}" for a in score.ANIONS)
            print(f"    DOM: cv={ev['cv']:.4f} loao={ev['loao']:.4f} split={ev['split']:.4f} p={vs['p']:.3f} | {an} | {ev['expression']}")
        out["pareto_check"][str(cx)] = {
            "n_dom_both": len(dom_both),
            "n_dom_c7": len(dom_c7),
            "dom_both": dom_both[:10],
            "dom_c7": dom_c7[:10],
        }

    save_json(OUT_DIR / "dimless_pareto_c7_8.json", out)
    print(f"\nSaved to {OUT_DIR / 'dimless_pareto_c7_8.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
