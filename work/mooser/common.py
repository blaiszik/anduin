"""Shared utilities for Mooser's complexity 5-8 tau-class search.

All search scoring and selection operates strictly on the 460 `train` rows
(`split == 'train'`). The 116 `test` rows and full-576 scores are never used
during search or candidate selection, and are evaluated only afterward via the
frozen `score.py` protocols.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import score  # noqa: E402

INNER_SEED = 20261213


def load_train_and_all():
    cols = score.load()
    tr_mask = cols["split"] == "train"
    tr_idx = np.flatnonzero(tr_mask)
    tr_cols = score.take(cols, tr_idx)
    return cols, tr_cols, tr_idx


def fast_stump_acc_single(v: np.ndarray, y: np.ndarray) -> float:
    """Exact stump accuracy matching score.fit_stump + score.apply_stump.

    Non-finite values are always predicted -1.
    """
    ok = np.isfinite(v)
    n_total = len(y)
    vo = v[ok]
    yo = y[ok]
    n_ok = len(vo)
    nan_right = int(((~ok) & (y == -1)).sum())
    if n_ok == 0:
        return nan_right / n_total
    order = np.argsort(vo, kind="mergesort")
    vs = vo[order]
    ys = yo[order]
    pos = np.cumsum(ys == 1)
    neg = np.cumsum(ys == -1)
    tp = int(pos[-1])
    tn = int(neg[-1])
    diff = np.empty(n_ok, dtype=bool)
    diff[:-1] = vs[1:] > vs[:-1]
    diff[-1] = True
    p = pos[diff]
    ne = neg[diff]
    best_lt = max(tn, int((p + tn - ne).max()))
    best_gt = max(tp, int((ne + tp - p).max()))
    return (nan_right + max(best_lt, best_gt)) / n_total


def fast_stump_acc_batch(V: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Score a 2D array V of shape (M, N) against binary labels y in {-1, +1}."""
    m, n = V.shape
    out = np.empty(m, dtype=np.float64)
    y_pos = (y == 1)
    y_neg = ~y_pos
    n_pos = int(y_pos.sum())
    n_neg = n - n_pos

    # Fast path for all-finite rows in chunks using vectorized argsort
    finite_all = np.all(np.isfinite(V), axis=1)
    fin_idx = np.flatnonzero(finite_all)
    if len(fin_idx) > 0:
        Vf = V[fin_idx]
        order = np.argsort(Vf, axis=1, kind="mergesort")
        rows = np.arange(len(fin_idx))[:, None]
        Vs = Vf[rows, order]
        Ys_pos = y_pos[order]
        # cumsum of pos and neg along axis=1
        pos = np.cumsum(Ys_pos, axis=1, dtype=np.int32)
        neg = np.arange(1, n + 1, dtype=np.int32)[None, :] - pos
        # Valid cut positions: where Vs[:, i+1] > Vs[:, i], plus last column
        valid = np.empty((len(fin_idx), n), dtype=bool)
        valid[:, :-1] = Vs[:, 1:] > Vs[:, :-1]
        valid[:, -1] = True
        lt = np.where(valid, pos + (n_neg - neg), -1)
        gt = np.where(valid, neg + (n_pos - pos), -1)
        best = np.maximum(np.maximum(lt.max(axis=1), n_neg), np.maximum(gt.max(axis=1), n_pos))
        out[fin_idx] = best / float(n)

    # Slow path for rows containing NaN/inf
    bad_idx = np.flatnonzero(~finite_all)
    for i in bad_idx:
        out[i] = fast_stump_acc_single(V[i], y)
    return out


def make_inner_cv_folds(y_tr: np.ndarray, repeats: int = 5, n_folds: int = 5):
    """Deterministic stratified folds strictly inside the 460 train rows."""
    rng = np.random.default_rng(INNER_SEED)
    folds = []
    for _ in range(repeats):
        fold = np.empty(len(y_tr), dtype=int)
        for c in (1, -1):
            idx = rng.permutation(np.flatnonzero(y_tr == c))
            fold[idx] = np.arange(len(idx)) % n_folds
        folds.append(fold)
    return folds


def eval_train_inner_metrics(v_tr: np.ndarray, tr_cols: dict, inner_folds) -> dict:
    """Compute strictly train-only metrics: train_acc, inner_cv, train_loao, min_anion_loao."""
    y = tr_cols["label"]
    n = len(y)
    v_clean = np.where(np.isfinite(v_tr), v_tr, np.nan)
    st = score.fit_stump(v_clean, y)
    pred_tr = score.apply_stump(v_clean, *st)
    tr_acc = score.accuracy(pred_tr, y)

    # Inner CV on train
    rep_accs = []
    for fold in inner_folds:
        ok = np.zeros(n, dtype=bool)
        for k in range(5):
            tr_m = fold != k
            te_m = fold == k
            stk = score.fit_stump(v_clean[tr_m], y[tr_m])
            ok[te_m] = score.apply_stump(v_clean[te_m], *stk) == y[te_m]
        rep_accs.append(float(ok.mean()))
    inner_cv = float(np.mean(rep_accs))

    # Train-internal LOAO (strictly within the 460 train rows)
    X_an = tr_cols["X"]
    loao_vals = {}
    for an in score.ANIONS:
        tr_m = X_an != an
        te_m = X_an == an
        sta = score.fit_stump(v_clean[tr_m], y[tr_m])
        pa = score.apply_stump(v_clean[te_m], *sta)
        loao_vals[an] = score.balanced_accuracy(pa, y[te_m])
    tr_loao = float(np.mean(list(loao_vals.values())))
    tr_loao_min = float(np.min(list(loao_vals.values())))

    return {
        "train_acc": tr_acc,
        "inner_cv": inner_cv,
        "train_loao": tr_loao,
        "train_loao_min": tr_loao_min,
        "train_loao_by_anion": loao_vals,
        "train_pred_bits": pack_bits(pred_tr == 1),
    }


def pack_bits(mask: np.ndarray) -> str:
    return np.packbits(mask.astype(np.uint8)).tobytes().hex()


def verify_and_score_full(expr: str, cols: dict, tau_res: dict) -> dict | None:
    """Validate expression against frozen score.py and compute all 4 protocols + McNemar vs tau."""
    try:
        model = score.TrackA(expr)
    except score.ExpressionError:
        return None
    if model.inputs != "radii+charges" or model.complexity > score.TAU_COMPLEXITY:
        return None
    res = score.run_protocols(model, cols)
    vs = score.compare(res, tau_res)
    # Full binary prediction vector on all 576 compounds
    full_pred = model.predict((res["threshold"], res["side"]), cols)
    cv_maj_pred = np.where(res["cv_rate"] >= 0.5, cols["label"], -cols["label"])
    return {
        "expression": model.expression,
        "complexity": model.complexity,
        "inputs": model.inputs,
        "threshold": res["threshold"],
        "side": res["side"],
        "n_not_finite": res["n_not_finite"],
        "full": res["full"],
        "split": res["split"],
        "cv": res["cv"],
        "cv_lo": res["cv_lo"],
        "cv_hi": res["cv_hi"],
        "loao": res["loao"],
        "loao_by_anion": res["loao_by_anion"],
        "vs_tau": vs,
        "full_pred_bits": pack_bits(full_pred == 1),
        "cv_maj_bits": pack_bits(cv_maj_pred == 1),
    }


def canon_subexpr_key(v: np.ndarray, probe_idx: np.ndarray):
    """Unsupervised canonical hash up to sign flip (uses X values only, never labels)."""
    fin = np.isfinite(v)
    n_fin = int(fin.sum())
    if n_fin < 20:
        return None
    vp = v[probe_idx]
    fp = np.isfinite(vp)
    nz = fp & (np.abs(vp) > 1e-12)
    if np.any(nz):
        sgn = 1.0 if vp[np.flatnonzero(nz)[0]] > 0 else -1.0
    else:
        nz_all = fin & (np.abs(v) > 1e-12)
        if not np.any(nz_all):
            return None
        sgn = 1.0 if v[np.flatnonzero(nz_all)[0]] > 0 else -1.0
    w = v * sgn
    wf = w[fin]
    if float(np.max(wf) - np.min(wf)) < 1e-11:
        return None
    # Guard against huge overflow floats that break round
    if float(np.max(np.abs(wf))) > 1e12:
        return None
    wp = np.where(fp, np.round(w[probe_idx], 6), np.nan)
    return (
        n_fin,
        round(float(np.mean(wf)), 5),
        round(float(np.std(wf)), 5),
        tuple(None if np.isnan(x) else float(x) for x in wp),
    )


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
