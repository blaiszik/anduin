#!/usr/bin/env python3
"""Streaming exhaustive search of radii-only Track A expressions at complexity c=4.

Builds exact DP pools for c = 0..3 (identical to search_radii.py), then streams
every c=4 expression without retaining the c=4 value arrays in memory.

Reports:
  - exact candidate counts at c=0..4 (raw generated, unique rank sigs at c<=3)
  - top expressions selected on the paper's `train` split (460 rows), both
    overall and restricted to finite_only (n_not_finite == 0)
  - exact tie count against bartel_tau (McNemar p >= 0.05) across all
    candidates passing the generous full-accuracy pre-screen (>= pre_screen_min)
  - checkpointing every chunk to disk so progress is visible

Note on unary minus (cost 0 in score.py):
  As in search_radii.py, handles exp(-e), a**(-b), and log(-e)/sqrt(-e) when
  min(e) < 0. Top-level negation is redundant under fit_stump.

Usage:
    python work/pettifor/search_radii_c4.py --out work/pettifor/radii_c4.json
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


def run_c4(top_k: int = 30, pre_screen_min: int = 475, max_pairs: int | None = None):
    t_start = time.time()
    cols = score.load()
    y_all = cols["label"]
    train_mask = cols["split"] == "train"
    y_tr = y_all[train_mask]
    n_tr = len(y_tr)
    n_all = len(y_all)

    tau_model = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
    tau_res = score.run_protocols(tau_model, cols)

    # Build exact pools[0..3]
    pools: dict[int, list[tuple[str, np.ndarray, bool]]] = {c: [] for c in range(4)}
    seen_val_keys: set[bytes] = set()

    def register(c: int, expr: str, v: np.ndarray) -> bool:
        k = sr.value_key(v)
        if k is None or k in seen_val_keys:
            return False
        seen_val_keys.add(k)
        pools[c].append((expr, v, sr.is_constant(v)))
        return True

    for name in sr.RADII_NAMES:
        register(0, name, cols[name].astype(np.float64))
    for n in sr.CONSTANTS:
        register(1, str(n), np.full(n_all, float(n), dtype=np.float64))

    for c in range(1, 4):
        for expr, v, cst in pools[c - 1]:
            if cst and c > 1:
                continue
            for fn in ("log", "exp", "sqrt", "abs"):
                register(c, f"{fn}({expr})", sr.eval_unary(fn, v))
            register(c, f"exp(-({expr}))", sr.eval_unary("exp", -v))
            if np.nanmin(v) < 0:
                for fn in ("log", "sqrt"):
                    register(c, f"{fn}(-({expr}))", sr.eval_unary(fn, -v))
        for a in range(0, c):
            b = (c - 1) - a
            for ea, va, ca in pools[a]:
                for eb, vb, cb in pools[b]:
                    if ca and cb:
                        continue
                    wa, wb = sr.wrap(ea), sr.wrap(eb)
                    if a <= b:
                        register(c, f"{wa}+{wb}", sr.eval_binop("+", va, vb))
                        register(c, f"{wa}*{wb}", sr.eval_binop("*", va, vb))
                    register(c, f"{wa}-{wb}", sr.eval_binop("-", va, vb))
                    register(c, f"{wa}/{wb}", sr.eval_binop("/", va, vb))
                    register(c, f"{wa}**{wb}", sr.eval_binop("**", va, vb))
                    if not (cb and float(np.nanmin(vb)) == 0.0):
                        register(c, f"{wa}**(-{wb})", sr.eval_binop("**", va, -vb))

    print(
        f"Built pools 0..3 in {time.time() - t_start:.2f}s: "
        + ", ".join(f"c{c}={len(pools[c])}" for c in range(4)),
        flush=True,
    )

    # Free seen_val_keys to save memory while streaming c=4
    del seen_val_keys

    # Fast train-slice cache for pools 0..3
    pools_tr = {c: [v[train_mask] for _, v, _ in pools[c]] for c in range(4)}

    # Pre-screen heaps: store (train_right, -len(expr), expr)
    heap_all: list[tuple[int, int, str]] = []
    heap_fin: list[tuple[int, int, str]] = []
    # For tie counting, deduplicate by full prediction vector bytes
    seen_tie_preds: set[bytes] = set()
    tie_candidates: list[tuple[int, str]] = []  # (full_r, expr)
    raw_c4 = 0
    finite_c4 = 0
    nonconst_c4 = 0

    def fast_eval_and_track(expr: str, v_all: np.ndarray, v_tr_opt: np.ndarray | None = None):
        nonlocal raw_c4, finite_c4, nonconst_c4
        raw_c4 += 1
        ok_all = np.isfinite(v_all)
        n_ok = int(ok_all.sum())
        if n_ok == 0:
            return
        n_fin_check = (n_ok == n_all)
        if n_fin_check:
            finite_c4 += 1
        # Quick constant check
        v_ok = v_all[ok_all]
        if n_fin_check and v_ok.max() == v_ok.min():
            return
        nonconst_c4 += 1

        # Compute train accuracy first
        vt = v_all[train_mask] if v_tr_opt is None else v_tr_opt
        tr_r, _, _ = sr.fast_stump_acc(vt, y_tr)

        # Track top heaps (keep generous buffer of 4*top_k so pred-dedup still leaves top_k unique)
        buf = top_k * 6
        item = (tr_r, -len(expr), expr)
        if len(heap_all) < buf:
            heapq.heappush(heap_all, item)
        elif item > heap_all[0]:
            heapq.heapreplace(heap_all, item)

        if n_fin_check:
            if len(heap_fin) < buf:
                heapq.heappush(heap_fin, item)
            elif item > heap_fin[0]:
                heapq.heapreplace(heap_fin, item)

        # Only compute full stump if train accuracy is competitive (saving ~90% of work!)
        # Wait: full_r <= tr_r + (n_all - n_tr) = tr_r + 116
        if tr_r + (n_all - n_tr) >= pre_screen_min:
            full_r, thr_f, side_f = sr.fast_stump_acc(v_all, y_all)
            if full_r >= pre_screen_min:
                pred_f = score.apply_stump(v_all, thr_f, side_f)
                pb = (pred_f == 1).tobytes()
                if pb not in seen_tie_preds:
                    seen_tie_preds.add(pb)
                    tie_candidates.append((full_r, expr))

    # Stream c=4
    t_c4 = time.time()
    n_pairs = 0
    done_early = False

    # 1. Unary functions on pools[3]
    for idx, (expr, v, cst) in enumerate(pools[3]):
        if cst:
            continue
        if max_pairs is not None and n_pairs >= max_pairs:
            done_early = True
            break
        n_pairs += 1
        for fn in ("log", "exp", "sqrt", "abs"):
            fast_eval_and_track(f"{fn}({expr})", sr.eval_unary(fn, v))
        fast_eval_and_track(f"exp(-({expr}))", sr.eval_unary("exp", -v))
        if np.nanmin(v) < 0:
            for fn in ("log", "sqrt"):
                fast_eval_and_track(f"{fn}(-({expr}))", sr.eval_unary(fn, -v))
        if idx % 10000 == 0 and idx > 0:
            print(
                f"  [unary c3] {idx}/{len(pools[3])}  raw={raw_c4}  "
                f"best_tr={(heap_all[0][0] if heap_all else 0)}  t={time.time()-t_c4:.1f}s",
                flush=True,
            )

    # 2. Binary ops: (a, b) in [(0,3), (1,2), (2,1), (3,0)]
    for a in range(0, 4):
        if done_early:
            break
        b = 3 - a
        la, lb = len(pools[a]), len(pools[b])
        print(f"  [binop a={a} ({la}) x b={b} ({lb})] starting at t={time.time()-t_c4:.1f}s", flush=True)
        for ia, (ea, va, ca) in enumerate(pools[a]):
            if done_early:
                break
            wa = sr.wrap(ea)
            for ib, (eb, vb, cb) in enumerate(pools[b]):
                if ca and cb:
                    continue
                if max_pairs is not None and n_pairs >= max_pairs:
                    done_early = True
                    break
                n_pairs += 1
                wb = sr.wrap(eb)
                if a <= b:
                    fast_eval_and_track(f"{wa}+{wb}", sr.eval_binop("+", va, vb))
                    fast_eval_and_track(f"{wa}*{wb}", sr.eval_binop("*", va, vb))
                fast_eval_and_track(f"{wa}-{wb}", sr.eval_binop("-", va, vb))
                fast_eval_and_track(f"{wa}/{wb}", sr.eval_binop("/", va, vb))
                fast_eval_and_track(f"{wa}**{wb}", sr.eval_binop("**", va, vb))
                if not (cb and float(np.nanmin(vb)) == 0.0):
                    fast_eval_and_track(f"{wa}**(-{wb})", sr.eval_binop("**", va, -vb))
            if (ia + 1) % max(1, la // 5) == 0:
                max_tr = max((x[0] for x in heap_all), default=0)
                max_tr_f = max((x[0] for x in heap_fin), default=0)
                print(
                    f"    a={a} b={b}: {ia+1}/{la}  raw={raw_c4}  "
                    f"max_tr={max_tr/n_tr:.4f}  max_tr_fin={max_tr_f/n_tr:.4f}  "
                    f"tie_cands={len(tie_candidates)}  t={time.time()-t_c4:.1f}s",
                    flush=True,
                )

    c4_elapsed = time.time() - t_c4
    print(f"Finished c=4 streaming in {c4_elapsed:.1f}s (raw={raw_c4}, nonconst={nonconst_c4}, finite={finite_c4}, early_stop={done_early})", flush=True)

    def score_heap(heap):
        items = sorted(heap, key=lambda x: (-x[0], -x[1], x[2]))
        seen_pred = set()
        out = []
        for tr_r, _, expr in items:
            try:
                m = score.TrackA(expr)
                res = score.run_protocols(m, cols)
            except Exception:
                continue
            # Deduplicate by full prediction vector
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

    top_all = score_heap(heap_all)
    top_fin = score_heap(heap_fin)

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
        "inputs": list(sr.RADII_NAMES),
        "complexity_level": 4,
        "exhaustive": not done_early,
        "pools_0_to_3": {c: len(pools[c]) for c in range(4)},
        "raw_c4_evaluated": raw_c4,
        "nonconst_c4": nonconst_c4,
        "finite_c4": finite_c4,
        "seconds_c4": round(c4_elapsed, 2),
        "pre_screen_min_full_correct": pre_screen_min,
        "unique_pred_candidates_ge_prescreen": len(tie_candidates),
        "ties_with_tau_count": len(ties),
        "ties_with_tau": ties,
        "top_by_train_all": top_all,
        "top_by_train_finite_only": top_fin,
        "tau_reference": {
            "full": tau_res["full"],
            "split": tau_res["split"],
            "cv": tau_res["cv"],
            "loao": tau_res["loao"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--pre-screen", type=int, default=475)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    res = run_c4(top_k=args.top_k, pre_screen_min=args.pre_screen, max_pairs=args.max_pairs)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2))
        print(f"Wrote {p}")
    print(f"Best overall (train-selected): {res['top_by_train_all'][0]['expression']}  cv={res['top_by_train_all'][0]['cv']:.4f}  loao={res['top_by_train_all'][0]['loao']:.4f}  nan={res['top_by_train_all'][0]['n_not_finite']}")
    print(f"Best finite  (train-selected): {res['top_by_train_finite_only'][0]['expression']}  cv={res['top_by_train_finite_only'][0]['cv']:.4f}  loao={res['top_by_train_finite_only'][0]['loao']:.4f}")
    print(f"Ties with tau (McNemar p >= 0.05): {res['ties_with_tau_count']}")


if __name__ == "__main__":
    main()
