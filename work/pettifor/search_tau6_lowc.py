#!/usr/bin/env python3
"""Exhaustive bottom-up enumeration of full tau6={rA,rB,rX,nA,nB,nX} Track A
expressions for low complexity (c = 0..3).

Reuses search_radii.py's exact AST complexity accounting (including cost-0
unary minus for exp(-e), a**(-b), and log(-e)/sqrt(-e) when min(e) < 0).

Reports exact candidate counts, top expressions selected on `train` (460 rows)
both overall and finite_only (n_not_finite == 0), best LOAO among top train
candidates, and exact tie count against bartel_tau (McNemar p >= 0.05).

Usage:
    python work/pettifor/search_tau6_lowc.py --max-c 2 --out work/pettifor/tau6_c2.json
    python work/pettifor/search_tau6_lowc.py --max-c 3 --stream-last --out work/pettifor/tau6_c3.json
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402
import search_radii as sr  # noqa: E402

TAU6 = ("rA", "rB", "rX", "nA", "nB", "nX")


def run_tau6(max_c: int = 2, stream_last: bool = False, top_k: int = 25, pre_screen: int = 475):
    t0 = time.time()
    cols = score.load()
    y_all = cols["label"]
    train_mask = cols["split"] == "train"
    y_tr = y_all[train_mask]
    n_tr = len(y_tr)
    n_all = len(y_all)

    tau_model = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
    tau_res = score.run_protocols(tau_model, cols)

    build_max = max_c - 1 if stream_last else max_c
    pools: dict[int, list[tuple[str, np.ndarray, bool]]] = {c: [] for c in range(build_max + 1)}
    seen_val_keys: set[bytes] = set()
    seen_rank_keys: set[bytes] = set()
    stats_by_c: dict[int, dict] = {}
    best_by_c: dict[int, list[dict]] = {}
    seen_tie_preds: set[bytes] = set()
    tie_candidates: list[tuple[int, str]] = []

    def register(c: int, expr: str, v: np.ndarray) -> bool:
        k = sr.value_key(v)
        if k is None or k in seen_val_keys:
            return False
        seen_val_keys.add(k)
        pools[c].append((expr, v, sr.is_constant(v)))
        return True

    for name in TAU6:
        register(0, name, cols[name].astype(np.float64))
    if build_max >= 1:
        for n in sr.CONSTANTS:
            register(1, str(n), np.full(n_all, float(n), dtype=np.float64))

    def score_level(c: int, raw_gen: int, tl: float):
        level_all: list[tuple[int, int, str]] = []
        level_fin: list[tuple[int, int, str]] = []
        n_rank_u = 0
        n_pred_u = 0
        local_preds: set[bytes] = set()
        for expr, v, cst in pools[c]:
            if cst:
                continue
            rk = sr.rank_signature(v)
            if rk is None or rk in seen_rank_keys:
                continue
            seen_rank_keys.add(rk)
            n_rank_u += 1
            ok = np.isfinite(v)
            is_fin = bool(ok.all())
            tr_r, _, _ = sr.fast_stump_acc(v[train_mask], y_tr)
            item = (tr_r, -len(expr), expr)
            level_all.append(item)
            if is_fin:
                level_fin.append(item)
            if tr_r + (n_all - n_tr) >= pre_screen:
                full_r, thr_f, side_f = sr.fast_stump_acc(v, y_all)
                pred_f = score.apply_stump(v, thr_f, side_f)
                pb = (pred_f == 1).tobytes()
                if pb not in local_preds:
                    local_preds.add(pb)
                    n_pred_u += 1
                if full_r >= pre_screen and pb not in seen_tie_preds:
                    seen_tie_preds.add(pb)
                    tie_candidates.append((full_r, expr))

        level_all.sort(key=lambda x: (-x[0], -x[1], x[2]))
        level_fin.sort(key=lambda x: (-x[0], -x[1], x[2]))
        top_scored = _score_list(level_all, top_k, cols, tau_res, n_tr)
        best_by_c[c] = top_scored
        top_fin = _score_list(level_fin, 10, cols, tau_res, n_tr)
        stats_by_c[c] = {
            "raw_generated": raw_gen,
            "unique_value_vecs": len(pools[c]),
            "new_rank_unique_nonconst": n_rank_u,
            "seconds": round(time.time() - tl, 2),
            "best_train_acc": top_scored[0]["train_acc"] if top_scored else None,
            "best_train_expr": top_scored[0]["expression"] if top_scored else None,
            "best_train_cv": top_scored[0]["cv"] if top_scored else None,
            "best_train_loao": top_scored[0]["loao"] if top_scored else None,
            "best_fin_train_expr": top_fin[0]["expression"] if top_fin else None,
            "best_fin_train_acc": top_fin[0]["train_acc"] if top_fin else None,
            "best_fin_cv": top_fin[0]["cv"] if top_fin else None,
            "best_fin_loao": top_fin[0]["loao"] if top_fin else None,
        }
        print(
            f"[tau6 c={c}] raw={raw_gen:>9d}  pool={len(pools[c]):>6d}  "
            f"rank_uniq={n_rank_u:>6d}  best_tr={stats_by_c[c]['best_train_acc'] or 0:.4f} "
            f"({stats_by_c[c]['best_train_expr']})  "
            f"best_fin={stats_by_c[c]['best_fin_train_acc'] or 0:.4f} "
            f"({stats_by_c[c]['best_fin_train_expr']})  t={stats_by_c[c]['seconds']:.2f}s",
            flush=True,
        )

    score_level(0, len(TAU6), t0)

    for c in range(1, build_max + 1):
        tl = time.time()
        raw_gen = len(sr.CONSTANTS) if c == 1 else 0
        for expr, v, cst in pools[c - 1]:
            if cst and c > 1:
                continue
            for fn in ("log", "exp", "sqrt", "abs"):
                raw_gen += 1
                register(c, f"{fn}({expr})", sr.eval_unary(fn, v))
            raw_gen += 1
            register(c, f"exp(-({expr}))", sr.eval_unary("exp", -v))
            if np.nanmin(v) < 0:
                for fn in ("log", "sqrt"):
                    raw_gen += 1
                    register(c, f"{fn}(-({expr}))", sr.eval_unary(fn, -v))
        for a in range(0, c):
            b = (c - 1) - a
            for ea, va, ca in pools[a]:
                for eb, vb, cb in pools[b]:
                    if ca and cb:
                        continue
                    wa, wb = sr.wrap(ea), sr.wrap(eb)
                    if a <= b:
                        raw_gen += 2
                        register(c, f"{wa}+{wb}", sr.eval_binop("+", va, vb))
                        register(c, f"{wa}*{wb}", sr.eval_binop("*", va, vb))
                    raw_gen += 3
                    register(c, f"{wa}-{wb}", sr.eval_binop("-", va, vb))
                    register(c, f"{wa}/{wb}", sr.eval_binop("/", va, vb))
                    register(c, f"{wa}**{wb}", sr.eval_binop("**", va, vb))
                    if not (cb and float(np.nanmin(vb)) == 0.0):
                        raw_gen += 1
                        register(c, f"{wa}**(-{wb})", sr.eval_binop("**", va, -vb))
        score_level(c, raw_gen, tl)

    if stream_last:
        c = max_c
        tl = time.time()
        del seen_val_keys, seen_rank_keys
        heap_all: list[tuple[int, int, str]] = []
        heap_fin: list[tuple[int, int, str]] = []
        raw_gen = 0
        nonconst = 0
        fin_cnt = 0
        buf = top_k * 6

        def visit(expr: str, v: np.ndarray):
            nonlocal raw_gen, nonconst, fin_cnt
            raw_gen += 1
            ok = np.isfinite(v)
            n_ok = int(ok.sum())
            if n_ok == 0:
                return
            is_fin = (n_ok == n_all)
            if is_fin:
                fin_cnt += 1
                v_ok = v
                if v_ok.max() == v_ok.min():
                    return
            nonconst += 1
            tr_r, _, _ = sr.fast_stump_acc(v[train_mask], y_tr)
            item = (tr_r, -len(expr), expr)
            if len(heap_all) < buf:
                heapq.heappush(heap_all, item)
            elif item > heap_all[0]:
                heapq.heapreplace(heap_all, item)
            if is_fin:
                if len(heap_fin) < buf:
                    heapq.heappush(heap_fin, item)
                elif item > heap_fin[0]:
                    heapq.heapreplace(heap_fin, item)
            if tr_r + (n_all - n_tr) >= pre_screen:
                full_r, thr_f, side_f = sr.fast_stump_acc(v, y_all)
                if full_r >= pre_screen:
                    pred_f = score.apply_stump(v, thr_f, side_f)
                    pb = (pred_f == 1).tobytes()
                    if pb not in seen_tie_preds:
                        seen_tie_preds.add(pb)
                        tie_candidates.append((full_r, expr))

        for expr, v, cst in pools[c - 1]:
            if cst:
                continue
            for fn in ("log", "exp", "sqrt", "abs"):
                visit(f"{fn}({expr})", sr.eval_unary(fn, v))
            visit(f"exp(-({expr}))", sr.eval_unary("exp", -v))
            if np.nanmin(v) < 0:
                for fn in ("log", "sqrt"):
                    visit(f"{fn}(-({expr}))", sr.eval_unary(fn, -v))

        for a in range(0, c):
            b = (c - 1) - a
            la = len(pools[a])
            print(f"  [tau6 c={c} stream] a={a} ({la}) x b={b} ({len(pools[b])})  t={time.time()-tl:.1f}s", flush=True)
            for ia, (ea, va, ca) in enumerate(pools[a]):
                wa = sr.wrap(ea)
                for eb, vb, cb in pools[b]:
                    if ca and cb:
                        continue
                    wb = sr.wrap(eb)
                    if a <= b:
                        visit(f"{wa}+{wb}", sr.eval_binop("+", va, vb))
                        visit(f"{wa}*{wb}", sr.eval_binop("*", va, vb))
                    visit(f"{wa}-{wb}", sr.eval_binop("-", va, vb))
                    visit(f"{wa}/{wb}", sr.eval_binop("/", va, vb))
                    visit(f"{wa}**{wb}", sr.eval_binop("**", va, vb))
                    if not (cb and float(np.nanmin(vb)) == 0.0):
                        visit(f"{wa}**(-{wb})", sr.eval_binop("**", va, -vb))
                if (ia + 1) % max(1, la // 4) == 0:
                    mx = max((x[0] for x in heap_all), default=0) / n_tr
                    mxf = max((x[0] for x in heap_fin), default=0) / n_tr
                    print(
                        f"    {ia+1}/{la}  raw={raw_gen}  max_tr={mx:.4f}  max_fin={mxf:.4f}  "
                        f"tie_cands={len(tie_candidates)}  t={time.time()-tl:.1f}s",
                        flush=True,
                    )

        top_all = _score_list(sorted(heap_all, key=lambda x: (-x[0], -x[1], x[2])), top_k, cols, tau_res, n_tr)
        top_fin = _score_list(sorted(heap_fin, key=lambda x: (-x[0], -x[1], x[2])), top_k, cols, tau_res, n_tr)
        best_by_c[c] = top_all
        best_by_c[f"{c}_finite_only"] = top_fin
        stats_by_c[c] = {
            "raw_generated": raw_gen,
            "nonconst": nonconst,
            "finite": fin_cnt,
            "streamed": True,
            "seconds": round(time.time() - tl, 2),
            "best_train_acc": top_all[0]["train_acc"] if top_all else None,
            "best_train_expr": top_all[0]["expression"] if top_all else None,
            "best_train_cv": top_all[0]["cv"] if top_all else None,
            "best_train_loao": top_all[0]["loao"] if top_all else None,
            "best_fin_train_expr": top_fin[0]["expression"] if top_fin else None,
            "best_fin_train_acc": top_fin[0]["train_acc"] if top_fin else None,
            "best_fin_cv": top_fin[0]["cv"] if top_fin else None,
            "best_fin_loao": top_fin[0]["loao"] if top_fin else None,
        }
        print(
            f"[tau6 c={c} DONE] raw={raw_gen}  nonconst={nonconst}  fin={fin_cnt}  "
            f"best_tr={stats_by_c[c]['best_train_acc']:.4f} ({stats_by_c[c]['best_train_expr']})  "
            f"best_fin={stats_by_c[c]['best_fin_train_acc']:.4f} ({stats_by_c[c]['best_fin_train_expr']})  "
            f"t={stats_by_c[c]['seconds']:.1f}s",
            flush=True,
        )

    ties = []
    for full_r, expr in sorted(tie_candidates, reverse=True):
        try:
            m = score.TrackA(expr)
            res = score.run_protocols(m, cols)
        except Exception:
            continue
        vs = score.compare(res, tau_res)
        if vs["p"] >= 0.05:
            ties.append({
                "expression": expr,
                "complexity": m.complexity,
                "full": res["full"],
                "split": res["split"],
                "cv": res["cv"],
                "loao": res["loao"],
                "n_not_finite": res["n_not_finite"],
                "p_vs_tau": vs["p"],
                "vs_tau_only_this": vs["only_this_right"],
                "vs_tau_only_tau": vs["only_other_right"],
            })

    return {
        "inputs": list(TAU6),
        "binary_ops": ["+", "-", "*", "/", "**"],
        "unary_funcs": ["log", "exp", "sqrt", "abs"],
        "unary_minus_cost_0": True,
        "literals": [0, sr.MAX_LITERAL],
        "max_complexity": max_c,
        "streamed_last_level": stream_last,
        "selection_rule": "max train-split accuracy (460 rows), ties broken by shorter expression string",
        "stats_by_c": stats_by_c,
        "best_by_c": best_by_c,
        "pre_screen_min_full_correct": pre_screen,
        "unique_pred_candidates_ge_prescreen": len(tie_candidates),
        "ties_with_tau_count": len(ties),
        "ties_with_tau": ties,
        "tau_reference": {
            "full": tau_res["full"],
            "split": tau_res["split"],
            "cv": tau_res["cv"],
            "loao": tau_res["loao"],
        },
    }


def _score_list(items, top_k, cols, tau_res, n_tr):
    seen_pred = set()
    out = []
    for tr_r, _, expr in items:
        try:
            m = score.TrackA(expr)
            res = score.run_protocols(m, cols)
        except Exception:
            continue
        pred = score.apply_stump(score.evaluate(m.tree, cols), res["threshold"], res["side"])
        pb = (pred == 1).tobytes()
        if pb in seen_pred:
            continue
        seen_pred.add(pb)
        vs = score.compare(res, tau_res)
        out.append({
            "expression": expr,
            "complexity": m.complexity,
            "train_acc": tr_r / n_tr,
            "full": res["full"],
            "split": res["split"],
            "cv": res["cv"],
            "cv_lo": res["cv_lo"],
            "cv_hi": res["cv_hi"],
            "loao": res["loao"],
            "loao_by_anion": {an: res["loao_by_anion"][an]["balanced_accuracy"] for an in score.ANIONS},
            "vs_tau_only_this": vs["only_this_right"],
            "vs_tau_only_tau": vs["only_other_right"],
            "vs_tau_p": vs["p"],
            "n_not_finite": res["n_not_finite"],
        })
        if len(out) >= top_k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-c", type=int, default=2)
    ap.add_argument("--stream-last", action="store_true")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--pre-screen", type=int, default=480)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    res = run_tau6(max_c=args.max_c, stream_last=args.stream_last, top_k=args.top_k, pre_screen=args.pre_screen)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2))
        print(f"Wrote {p}")
    print(f"Ties with tau (McNemar p >= 0.05): {res['ties_with_tau_count']}")


if __name__ == "__main__":
    main()
