#!/usr/bin/env python3
"""Exhaustive bottom-up enumeration of radii-only Track A expressions.

Follows score.py's exact grammar and complexity count:
  - inputs: rA, rB, rX (cost 0)
  - integer constants: 0..12 (cost 1)
  - unary functions: log, exp, sqrt, abs (cost 1)
  - binary operators: +, -, *, /, ** (cost 1)
  - unary minus: cost 0 (handled explicitly for exp(-e), a**(-b), and
    log(-e)/sqrt(-e) when e has negative values; top-level negation is
    redundant because fit_stump tries both '<' and '>')

Bottom-up DP deduplicates subexpressions by rounded finite value vector
(retaining the lowest-complexity representative) so equivalent algebraic
forms like (rA/rB)*rB and rA are merged before building higher complexities.

Top-level evaluation deduplicates classifiers by canonical rank signature
(including exact NaN mask, since NaN is always scored as nonperovskite)
and tracks the number of distinct full-dataset prediction vectors and
selection on the paper's `train` split (460 rows) only.

Usage:
    python work/pettifor/search_radii.py --max-c 4
    python work/pettifor/search_radii.py --max-c 4 --out work/pettifor/radii_c4.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
import score  # noqa: E402

RADII_NAMES = ("rA", "rB", "rX")
MAX_LITERAL = score.MAX_LITERAL
CONSTANTS = list(range(0, MAX_LITERAL + 1))


def value_key(v: np.ndarray) -> bytes | None:
    """Hashable key for a subexpression's exact numerical vector (with NaN mask).

    Rounds finite values to 8 significant digits (snapping |x| < 1e-12 to 0)
    so identities like exp(log(rA)) == rA collapse cleanly. Returns None if
    every entry is NaN.
    """
    finite = np.isfinite(v)
    if not finite.any():
        return None
    q = np.empty_like(v, dtype=np.float64)
    q[:] = np.nan
    vf = v[finite]
    small = np.abs(vf) < 1e-12
    vf_clean = np.where(small, 0.0, vf)
    with np.errstate(all="ignore"):
        mag = np.where(vf_clean == 0.0, 0.0, np.floor(np.log10(np.abs(vf_clean))))
        scale = np.power(10.0, 8.0 - mag)
        vr = np.where(vf_clean == 0.0, 0.0, np.round(vf_clean * scale) / scale)
    # normalize -0.0 to 0.0
    vr = np.where(vr == 0.0, 0.0, vr)
    q[finite] = vr
    # hash mask + finite rounded bytes
    h = hashlib.blake2b(digest_size=16)
    h.update(finite.tobytes())
    h.update(q[finite].tobytes())
    return h.digest()


def is_constant(v: np.ndarray) -> bool:
    finite = np.isfinite(v)
    if not finite.all():
        return False
    vf = v[finite]
    return float(np.ptp(vf)) == 0.0


def rank_signature(v: np.ndarray) -> bytes | None:
    """Canonical ordering signature for fit_stump (invariant to strictly monotone
    transforms, sensitive to NaN mask and reversed direction).

    Returns the lexicographically smaller of forward and reverse rank hashes.
    """
    finite = np.isfinite(v)
    n_fin = int(finite.sum())
    if n_fin == 0:
        return None
    # Discretize ties with 1e-12 relative/abs tolerance
    idx = np.flatnonzero(finite)
    vals = v[idx]
    order = np.argsort(vals, kind="stable")
    svals = vals[order]
    # Group ties
    ranks = np.zeros(n_fin, dtype=np.int32)
    r = 0
    for i in range(1, n_fin):
        if svals[i] - svals[i - 1] > 1e-12 * max(1.0, abs(svals[i]), abs(svals[i - 1])):
            r += 1
        ranks[i] = r
    full_fwd = np.full(len(v), -1, dtype=np.int32)
    full_fwd[idx[order]] = ranks
    full_rev = np.full(len(v), -1, dtype=np.int32)
    full_rev[idx[order]] = r - ranks
    bf = full_fwd.tobytes()
    br = full_rev.tobytes()
    best = bf if bf <= br else br
    return hashlib.blake2b(best, digest_size=16).digest()


def fast_stump_acc(values: np.ndarray, labels: np.ndarray) -> tuple[int, float, str]:
    """Fast equivalent of score.fit_stump returning (n_correct, threshold, side)."""
    ok = np.isfinite(values)
    v = values[ok]
    y = labels[ok]
    n_total = len(labels)
    if len(v) == 0:
        return int(np.sum(labels == -1)), float("inf"), "<"
    n_nan_neg = int(np.sum(labels[~ok] == -1))
    order = np.argsort(v, kind="stable")
    v = v[order]
    y = y[order]
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    pos_c = np.empty(len(v) + 1, dtype=np.int32)
    pos_c[0] = 0
    np.cumsum(y == 1, out=pos_c[1:])
    neg_c = np.arange(len(v) + 1, dtype=np.int32) - pos_c

    # Valid cut points: 0, indices where v[i] > v[i-1], and len(v)
    diff = np.empty(len(v) + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    if len(v) > 1:
        diff[1:-1] = v[1:] > v[:-1]
    cuts = np.flatnonzero(diff)

    right_lt = pos_c[cuts] + (n_neg - neg_c[cuts])
    right_gt = neg_c[cuts] + (n_pos - pos_c[cuts])
    best_lt = int(right_lt.max())
    best_gt = int(right_gt.max())
    if best_lt >= best_gt:
        side = "<"
        best_r = best_lt
        ci = int(cuts[int(np.argmax(right_lt))])
    else:
        side = ">"
        best_r = best_gt
        ci = int(cuts[int(np.argmax(right_gt))])
    if ci == 0:
        thr = float(v[0] - 1.0)
    elif ci == len(v):
        thr = float(v[-1] + 1.0)
    else:
        thr = float(0.5 * (v[ci - 1] + v[ci]))
    return best_r + n_nan_neg, thr, side


def eval_binop(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        if op == "+":
            out = a + b
        elif op == "-":
            out = a - b
        elif op == "*":
            out = a * b
        elif op == "/":
            out = a / b
        elif op == "**":
            out = np.power(a, b)
        else:
            raise ValueError(op)
    return np.where(np.isfinite(out), out, np.nan)


def eval_unary(fn: str, a: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        if fn == "log":
            out = np.log(a)
        elif fn == "exp":
            out = np.exp(a)
        elif fn == "sqrt":
            out = np.sqrt(a)
        elif fn == "abs":
            out = np.abs(a)
        else:
            raise ValueError(fn)
    return np.where(np.isfinite(out), out, np.nan)


def wrap(expr: str) -> str:
    return f"({expr})" if any(ch in expr for ch in "+-*/ ") else expr


def enumerate_radii(max_c: int, top_k: int = 25, max_pool_per_c: int = 200000, keep_preds_for_ties: bool = True):
    cols = score.load()
    y_all = cols["label"]
    train_mask = cols["split"] == "train"
    y_tr = y_all[train_mask]
    n_tr = len(y_tr)
    n_all = len(y_all)

    # Reference tau cv_rate for tie counting
    tau_model = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
    tau_res = score.run_protocols(tau_model, cols)
    tau_full_right = tau_res["full_correct"]
    tau_cv_right = tau_res["cv_rate"] >= 0.5

    # pools[c] = list of (expr_str, values_array, is_const)
    pools: dict[int, list[tuple[str, np.ndarray, bool]]] = {c: [] for c in range(max_c + 1)}
    seen_val_keys: set[bytes] = set()
    # Global top-level rank deduplication
    seen_rank_keys: set[bytes] = set()

    stats_by_c: dict[int, dict] = {}

    def register(c: int, expr: str, v: np.ndarray) -> bool:
        k = value_key(v)
        if k is None:
            return False
        if k in seen_val_keys:
            return False
        seen_val_keys.add(k)
        cst = is_constant(v)
        pools[c].append((expr, v, cst))
        return True

    # c = 0: raw variables rA, rB, rX
    for name in RADII_NAMES:
        register(0, name, cols[name].astype(np.float64))

    # c = 1: integer constants 0..12
    for n in CONSTANTS:
        register(1, str(n), np.full(n_all, float(n), dtype=np.float64))

    # Track non-constant rank-unique classifiers evaluated across all c
    best_by_c: dict[int, list[dict]] = {}
    all_candidates_for_ties: list[tuple[int, str, bytes]] = []  # (c, expr, full_pred_bytes)
    seen_pred_sigs: set[bytes] = set()

    def score_level(c: int, t0: float, raw_gen: int, new_vals: int, skipped_cap: bool):
        # Evaluate non-constant items in pools[c] for top-level rank uniqueness and train accuracy
        new_rank_unique = 0
        new_pred_unique = 0
        level_top: list[tuple[int, str, np.ndarray]] = []  # (train_correct, expr, v)
        for expr, v, cst in pools[c]:
            if cst:
                continue
            rk = rank_signature(v)
            if rk is None or rk in seen_rank_keys:
                continue
            seen_rank_keys.add(rk)
            new_rank_unique += 1
            tr_right, thr_tr, side_tr = fast_stump_acc(v[train_mask], y_tr)
            level_top.append((tr_right, expr, v))
            # Check full-dataset prediction vector uniqueness for fast tie pre-screen
            full_r, thr_f, side_f = fast_stump_acc(v, y_all)
            pred_f = score.apply_stump(v, thr_f, side_f)
            pb = (pred_f == 1).tobytes()
            if pb not in seen_pred_sigs:
                seen_pred_sigs.add(pb)
                new_pred_unique += 1
                if keep_preds_for_ties and full_r >= 470:
                    all_candidates_for_ties.append((c, expr, pb))

        level_top.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        top_scored = []
        for tr_right, expr, _ in level_top[:top_k]:
            m = score.TrackA(expr)
            res = score.run_protocols(m, cols)
            vs = score.compare(res, tau_res)
            top_scored.append({
                "expression": expr,
                "complexity": m.complexity,
                "train_acc": tr_right / n_tr,
                "full": res["full"],
                "split": res["split"],
                "cv": res["cv"],
                "cv_lo": res["cv_lo"],
                "cv_hi": res["cv_hi"],
                "loao": res["loao"],
                "loao_by_anion": {a: res["loao_by_anion"][a]["balanced_accuracy"] for a in score.ANIONS},
                "vs_tau_only_this": vs["only_this_right"],
                "vs_tau_only_tau": vs["only_other_right"],
                "vs_tau_p": vs["p"],
                "n_not_finite": res["n_not_finite"],
            })
        best_by_c[c] = top_scored
        dt = time.time() - t0
        stats_by_c[c] = {
            "raw_generated": raw_gen,
            "unique_value_vecs": len(pools[c]),
            "new_unique_vals": new_vals,
            "new_rank_unique_nonconst": new_rank_unique,
            "new_pred_unique_full": new_pred_unique,
            "seconds": round(dt, 2),
            "hit_pool_cap": skipped_cap,
            "best_train_acc": top_scored[0]["train_acc"] if top_scored else None,
            "best_train_expr": top_scored[0]["expression"] if top_scored else None,
            "best_train_cv": top_scored[0]["cv"] if top_scored else None,
            "best_train_loao": top_scored[0]["loao"] if top_scored else None,
        }
        print(
            f"[c={c}] raw={raw_gen:>9d}  pool={len(pools[c]):>7d}  "
            f"rank_uniq={new_rank_unique:>7d}  pred_uniq={new_pred_unique:>7d}  "
            f"best_tr={stats_by_c[c]['best_train_acc'] if top_scored else 0:.4f}  "
            f"expr={stats_by_c[c]['best_train_expr']}  t={dt:.2f}s"
            f"{'  [CAPPED]' if skipped_cap else ''}",
            flush=True,
        )

    # Score c = 0
    score_level(0, time.time(), len(RADII_NAMES), len(pools[0]), False)

    # Generate c = 1..max_c
    for c in range(1, max_c + 1):
        t0 = time.time()
        raw_gen = len(CONSTANTS) if c == 1 else 0
        skipped_cap = False

        # Unary functions on pools[c-1]
        for expr, v, cst in pools[c - 1]:
            if len(pools[c]) >= max_pool_per_c:
                skipped_cap = True
                break
            if cst and c > 1:
                continue
            for fn in ("log", "exp", "sqrt", "abs"):
                raw_gen += 1
                nv = eval_unary(fn, v)
                register(c, f"{fn}({expr})", nv)
            # Unary minus (cost 0) inside exp(-e)
            raw_gen += 1
            nv = eval_unary("exp", -v)
            register(c, f"exp(-({expr}))", nv)
            # Unary minus inside log/sqrt when v has negative values
            if np.nanmin(v) < 0:
                for fn in ("log", "sqrt"):
                    raw_gen += 1
                    nv = eval_unary(fn, -v)
                    register(c, f"{fn}(-({expr}))", nv)

        # Binary ops on pools[a] op pools[b] where a + b = c - 1
        for a in range(0, c):
            b = (c - 1) - a
            if skipped_cap:
                break
            for ea, va, ca in pools[a]:
                if skipped_cap:
                    break
                for eb, vb, cb in pools[b]:
                    if ca and cb:
                        continue
                    if len(pools[c]) >= max_pool_per_c:
                        skipped_cap = True
                        break
                    wa, wb = wrap(ea), wrap(eb)
                    # Commutative ops: +, *
                    if a <= b:
                        # Avoid double-generating same pair index? Safe enough to let value_key dedup
                        raw_gen += 2
                        register(c, f"{wa}+{wb}", eval_binop("+", va, vb))
                        register(c, f"{wa}*{wb}", eval_binop("*", va, vb))
                    # Non-commutative ops: -, /, **
                    raw_gen += 3
                    register(c, f"{wa}-{wb}", eval_binop("-", va, vb))
                    register(c, f"{wa}/{wb}", eval_binop("/", va, vb))
                    register(c, f"{wa}**{wb}", eval_binop("**", va, vb))
                    # Unary minus on exponent (cost 0): a**(-b), skipping b==0
                    if not (cb and float(np.nanmin(vb)) == 0.0):
                        raw_gen += 1
                        register(c, f"{wa}**(-{wb})", eval_binop("**", va, -vb))

        score_level(c, t0, raw_gen, len(pools[c]), skipped_cap)

    # Exact tie check against tau (using score.run_protocols / McNemar on cv_rate>=0.5)
    ties = []
    for c, expr, _ in all_candidates_for_ties:
        m = score.TrackA(expr)
        res = score.run_protocols(m, cols)
        vs = score.compare(res, tau_res)
        if vs["p"] >= 0.05:
            ties.append({
                "complexity": c,
                "expression": expr,
                "full": res["full"],
                "split": res["split"],
                "cv": res["cv"],
                "loao": res["loao"],
                "p_vs_tau": vs["p"],
            })

    summary = {
        "inputs": list(RADII_NAMES),
        "binary_ops": ["+", "-", "*", "/", "**"],
        "unary_funcs": ["log", "exp", "sqrt", "abs"],
        "unary_minus_cost_0": True,
        "literals": [0, MAX_LITERAL],
        "max_complexity": max_c,
        "max_pool_per_c": max_pool_per_c,
        "selection_rule": "max train-split accuracy (460 rows), ties broken by shorter expression string",
        "stats_by_c": stats_by_c,
        "best_by_c": best_by_c,
        "ties_with_tau_pre_screen_ge_470": len(all_candidates_for_ties),
        "ties_with_tau_count": len(ties),
        "ties_with_tau": ties,
        "tau_reference": {
            "full": tau_res["full"],
            "split": tau_res["split"],
            "cv": tau_res["cv"],
            "loao": tau_res["loao"],
        },
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-c", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-pool", type=int, default=200000)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    res = enumerate_radii(args.max_c, top_k=args.top_k, max_pool_per_c=args.max_pool)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2))
        print(f"Wrote {out_path}")
    print(f"Ties with tau (McNemar p >= 0.05 among full_correct >= 470): {res['ties_with_tau_count']}")


if __name__ == "__main__":
    main()
