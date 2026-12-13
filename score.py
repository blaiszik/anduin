#!/usr/bin/env python3
"""Frozen scorer for the perovskite tolerance-factor project. Do not edit.

    python score.py entries/bartel_tau                 one entry, every protocol
    python score.py entries/mine --against bartel_tau  paired comparison with another entry
    python score.py --expr "rB/rX"                     try a one-line descriptor without a file
    python score.py --expr=-rB                         (write it this way when it starts with a minus)
    python score.py --all                              the whole table, as markdown
    python score.py --all --json                       the same, machine-readable

An entry is a folder under entries/ with an entry.json (see PROBLEM.md):

  Track A, a one-line descriptor and one threshold:
      {"track": "A", "expression": "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))", ...}
  Track B, anything else:
      {"track": "B", "module": "model.py", ...}   with fit(train) -> state, predict(state, rows) -> labels

Needs numpy only. Every number it prints is deterministic.
"""
from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "abx3.csv"
SEED = 20190208
CV_REPEATS, CV_FOLDS = 20, 5
ANIONS = ["O", "F", "Cl", "Br", "I"]

TAU_INPUTS = ("rA", "rB", "rX", "nA", "nB", "nX")
EXTRA_INPUTS = ("chiA", "chiB", "chiX")
NUMERIC = TAU_INPUTS + EXTRA_INPUTS
FUNCS = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs}
BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
MAX_LITERAL = 12
TAU_COMPLEXITY = 8


# ---------------------------------------------------------------- data

def load(path: Path = DATA) -> dict:
    """Columns as numpy arrays. Text columns stay text; label is +1 (perovskite) or -1."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols: dict = {"n": len(rows)}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        if key in NUMERIC:
            cols[key] = np.array([float(v) if v != "" else np.nan for v in vals])
        elif key == "label":
            cols[key] = np.array([int(v) for v in vals])
        else:
            cols[key] = np.array(vals)
    return cols


def take(cols: dict, idx: np.ndarray) -> dict:
    out = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in cols.items()}
    out["n"] = int(len(idx))
    return out


# ---------------------------------------------------------------- track A: one line, one threshold

class ExpressionError(ValueError):
    pass


def parse_expression(text: str):
    """Check a Track A expression against the grammar. Returns (tree, complexity, names used)."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as err:
        raise ExpressionError(f"not a valid expression: {err.msg}") from None
    complexity = 0
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.BinOp):
            if type(node.op) not in BINOPS:
                raise ExpressionError(f"operator {type(node.op).__name__} is not allowed (use + - * / **)")
            complexity += 1
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                raise ExpressionError("only unary minus is allowed")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
                raise ExpressionError(f"only these functions are allowed: {', '.join(FUNCS)}")
            if len(node.args) != 1 or node.keywords:
                raise ExpressionError("functions take exactly one argument")
            complexity += 1
        elif isinstance(node, ast.Name):
            if node.id in FUNCS:
                continue
            if node.id not in NUMERIC:
                raise ExpressionError(f"unknown name '{node.id}' (inputs: {', '.join(NUMERIC)})")
            names.add(node.id)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ExpressionError(
                    f"constant {node.value!r}: only whole numbers are allowed, so that nothing is fitted but the threshold"
                )
            if abs(node.value) > MAX_LITERAL:
                raise ExpressionError(f"constant {node.value}: whole numbers up to {MAX_LITERAL} only")
            complexity += 1
        elif isinstance(node, (ast.operator, ast.unaryop, ast.Load)):
            continue
        else:
            raise ExpressionError(f"{type(node).__name__} is not allowed in a descriptor")
    return tree, complexity, names


def evaluate(tree, cols: dict) -> np.ndarray:
    def go(node):
        if isinstance(node, ast.Expression):
            return go(node.body)
        if isinstance(node, ast.BinOp):
            return BINOPS[type(node.op)](go(node.left), go(node.right))
        if isinstance(node, ast.UnaryOp):
            value = go(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call):
            return FUNCS[node.func.id](go(node.args[0]))
        if isinstance(node, ast.Name):
            return cols[node.id].astype(float)
        return float(node.value)

    with np.errstate(all="ignore"):
        out = np.asarray(go(tree), dtype=float)
    if out.shape == ():
        out = np.full(cols["n"], float(out))
    return np.where(np.isfinite(out), out, np.nan)


def fit_stump(values: np.ndarray, labels: np.ndarray):
    """One threshold and a side, chosen for the best accuracy on these rows.

    Returns (threshold, side): side '<' reads "perovskite when value < threshold".
    A value that is not a finite number is always called nonperovskite.
    Ties go to the cut with the widest gap between neighbouring values, then to '<'.
    """
    ok = ~np.isnan(values)
    v, y = values[ok], labels[ok]
    if len(v) == 0:
        return math.inf, "<"
    order = np.argsort(v, kind="stable")
    v, y = v[order], y[order]
    pos = np.concatenate([[0], np.cumsum(y == 1)])
    neg = np.concatenate([[0], np.cumsum(y == -1)])
    n_pos, n_neg = pos[-1], neg[-1]
    # a cut after i sorted values (i = 0..n); only where neighbouring values differ
    cuts = [0] + [i for i in range(1, len(v)) if v[i] > v[i - 1]] + [len(v)]
    best = None
    for i in cuts:
        if i == 0:
            thr, gap = v[0] - 1.0, 0.0
        elif i == len(v):
            thr, gap = v[-1] + 1.0, 0.0
        else:
            thr, gap = (v[i - 1] + v[i]) / 2.0, v[i] - v[i - 1]
        for side, right in (("<", pos[i] + (n_neg - neg[i])), (">", neg[i] + (n_pos - pos[i]))):
            key = (int(right), gap, side == "<")
            if best is None or key > best[0]:
                best = (key, float(thr), side)
    return best[1], best[2]


def apply_stump(values: np.ndarray, threshold: float, side: str) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        hit = values < threshold if side == "<" else values > threshold
    return np.where(~np.isnan(values) & hit, 1, -1)


class TrackA:
    track = "A"

    def __init__(self, expression: str):
        self.expression = expression.strip()
        self.tree, self.complexity, names = parse_expression(self.expression)
        self.inputs = "radii+charges" if names <= set(TAU_INPUTS) else "radii+charges+electronegativity"

    def fit(self, train: dict):
        return fit_stump(evaluate(self.tree, train), train["label"])

    def predict(self, state, rows: dict) -> np.ndarray:
        return apply_stump(evaluate(self.tree, rows), *state)


class TrackB:
    track = "B"
    complexity = None
    inputs = "free"

    def __init__(self, module_path: Path):
        spec = importlib.util.spec_from_file_location(f"entry_{module_path.parent.name}", module_path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        for name in ("fit", "predict"):
            if not callable(getattr(self.module, name, None)):
                raise ExpressionError(f"{module_path} must define {name}()")

    def fit(self, train: dict):
        return self.module.fit(train)

    def predict(self, state, rows: dict) -> np.ndarray:
        hidden = {k: v for k, v in rows.items() if k != "label"}  # a model never sees the labels it is scored on
        out = np.asarray(self.module.predict(state, hidden)).astype(int)
        if out.shape != (rows["n"],) or not np.isin(out, (1, -1)).all():
            raise ExpressionError("predict() must return one label, +1 or -1, per row")
        return out


def load_entry(path: Path):
    meta = json.loads((path / "entry.json").read_text())
    if meta.get("track") == "A":
        model = TrackA(meta["expression"])
    elif meta.get("track") == "B":
        model = TrackB(path / meta.get("module", "model.py"))
    else:
        raise ExpressionError(f"{path.name}: entry.json needs \"track\": \"A\" or \"B\"")
    return meta, model


# ---------------------------------------------------------------- protocols

def accuracy(pred, y) -> float:
    return float(np.mean(pred == y))


def balanced_accuracy(pred, y) -> float:
    parts = [np.mean(pred[y == c] == c) for c in (1, -1) if np.any(y == c)]
    return float(np.mean(parts))


def stratified_folds(labels: np.ndarray, rng) -> np.ndarray:
    fold = np.empty(len(labels), dtype=int)
    for c in (1, -1):
        idx = rng.permutation(np.flatnonzero(labels == c))
        fold[idx] = np.arange(len(idx)) % CV_FOLDS
    return fold


def run_protocols(model, cols: dict) -> dict:
    y = cols["label"]
    everyone = np.arange(cols["n"])
    out: dict = {}

    state = model.fit(cols)
    pred = model.predict(state, cols)
    out["full"] = accuracy(pred, y)
    out["full_correct"] = (pred == y)
    if model.track == "A":
        out["threshold"], out["side"] = state
        out["n_not_finite"] = int(np.isnan(evaluate(model.tree, cols)).sum())

    train, test = everyone[cols["split"] == "train"], everyone[cols["split"] == "test"]
    state = model.fit(take(cols, train))
    out["split"] = accuracy(model.predict(state, take(cols, test)), y[test])

    rng = np.random.default_rng(SEED)
    right = np.zeros(cols["n"])
    per_repeat = []
    for _ in range(CV_REPEATS):
        fold = stratified_folds(y, rng)
        ok = np.zeros(cols["n"], dtype=bool)
        for k in range(CV_FOLDS):
            tr, te = everyone[fold != k], everyone[fold == k]
            state = model.fit(take(cols, tr))
            ok[te] = model.predict(state, take(cols, te)) == y[te]
        right += ok
        per_repeat.append(ok.mean())
    out["cv"] = float(np.mean(per_repeat))
    out["cv_rate"] = right / CV_REPEATS          # per compound: share of repeats it was called correctly
    boot = np.random.default_rng(SEED + 1).integers(0, cols["n"], size=(2000, cols["n"]))
    means = out["cv_rate"][boot].mean(axis=1)
    out["cv_lo"], out["cv_hi"] = (float(x) for x in np.percentile(means, [2.5, 97.5]))

    out["loao_by_anion"] = {}
    for anion in ANIONS:
        tr, te = everyone[cols["X"] != anion], everyone[cols["X"] == anion]
        state = model.fit(take(cols, tr))
        p = model.predict(state, take(cols, te))
        out["loao_by_anion"][anion] = {
            "n": int(len(te)),
            "balanced_accuracy": balanced_accuracy(p, y[te]),
            "accuracy": accuracy(p, y[te]),
        }
    out["loao"] = float(np.mean([v["balanced_accuracy"] for v in out["loao_by_anion"].values()]))
    return out


def mcnemar(a_right: np.ndarray, b_right: np.ndarray):
    """Exact two-sided test on the compounds the two entries disagree about."""
    only_a = int(np.sum(a_right & ~b_right))
    only_b = int(np.sum(~a_right & b_right))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n)
    return only_a, only_b, p


def compare(res: dict, ref: dict) -> dict:
    a, b, p = mcnemar(res["cv_rate"] >= 0.5, ref["cv_rate"] >= 0.5)
    return {"only_this_right": a, "only_other_right": b, "p": p}


# ---------------------------------------------------------------- output

def public(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("full_correct", "cv_rate")}


def report(name: str, meta: dict, model, res: dict, versus=None) -> str:
    lines = [f"{name}   track {model.track}"]
    if model.track == "A":
        lines.append(f"  expression   {model.expression}")
        note = "" if model.complexity <= TAU_COMPLEXITY else f"   (tau is {TAU_COMPLEXITY}; above it this is not a tau-class descriptor)"
        lines.append(f"  complexity   {model.complexity}{note}")
        lines.append(f"  inputs       {model.inputs}")
        lines.append(f"  rule         perovskite when value {res['side']} {res['threshold']:.4g}   (fitted on all 576)")
        if res["n_not_finite"]:
            lines.append(f"  not finite   {res['n_not_finite']} compounds, always called nonperovskite")
    lines += [
        f"  full         {res['full']:.4f}   all 576, threshold fitted on the same 576",
        f"  split        {res['split']:.4f}   the paper's 116 test compounds, threshold from its 460",
        f"  cv           {res['cv']:.4f}   {CV_REPEATS}x{CV_FOLDS}-fold; 95% interval {res['cv_lo']:.4f} to {res['cv_hi']:.4f}",
        f"  loao         {res['loao']:.4f}   leave one anion out, balanced accuracy, mean of five",
    ]
    for anion, v in res["loao_by_anion"].items():
        lines.append(f"      {anion:<3} n={v['n']:<4} balanced {v['balanced_accuracy']:.4f}   plain {v['accuracy']:.4f}")
    if versus:
        other, c = versus
        lines.append(
            f"  against {other}: right where it is wrong on {c['only_this_right']} compounds, wrong where it is right on "
            f"{c['only_other_right']}; exact McNemar p = {c['p']:.3f}"
        )
    return "\n".join(lines)


def table(results: list) -> str:
    head = "| entry | track | inputs | complexity | full | split | cv (95% interval) | loao | against bartel_tau | authors |"
    rule = "|---|---|---|---|---|---|---|---|---|---|"
    body = []
    for name, meta, model, res, versus in sorted(results, key=lambda r: (-r[3]["loao"], -r[3]["cv"], r[0])):
        vs = "" if not versus else f"+{versus['only_this_right']} / -{versus['only_other_right']}, p={versus['p']:.2f}"
        body.append(
            f"| {name} | {model.track} | {model.inputs} | {model.complexity if model.complexity is not None else ''} | "
            f"{res['full']:.4f} | {res['split']:.4f} | {res['cv']:.4f} ({res['cv_lo']:.3f}-{res['cv_hi']:.3f}) | "
            f"{res['loao']:.4f} | {vs} | {', '.join(meta.get('authors', []))} |"
        )
    return "\n".join([head, rule, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entry", nargs="?", help="an entry folder, for example entries/bartel_tau")
    ap.add_argument("--expr", help="score a Track A expression without making an entry")
    ap.add_argument("--against", help="name of another entry to compare with, compound by compound")
    ap.add_argument("--all", action="store_true", help="score every entry and print the table")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args()
    cols = load()

    try:
        if args.all:
            results, failed = [], []
            ref = None
            if (ROOT / "entries" / "bartel_tau" / "entry.json").exists():
                ref = run_protocols(load_entry(ROOT / "entries" / "bartel_tau")[1], cols)
            for path in sorted((ROOT / "entries").iterdir()):
                if not (path / "entry.json").exists():
                    continue
                try:
                    meta, model = load_entry(path)
                    res = run_protocols(model, cols)
                except Exception as err:  # one broken entry must not hide the others
                    failed.append((path.name, f"{type(err).__name__}: {err}"))
                    continue
                versus = compare(res, ref) if ref and path.name != "bartel_tau" else None
                results.append((path.name, meta, model, res, versus))
            if args.json:
                print(json.dumps(
                    {"entries": [{"entry": n, "track": mo.track, "inputs": mo.inputs, "complexity": mo.complexity,
                                  "authors": me.get("authors", []), **public(r), "against_bartel_tau": v}
                                 for n, me, mo, r, v in results],
                     "failed": [{"entry": n, "error": e} for n, e in failed]}, indent=1))
            else:
                print(table(results))
                for name, err in failed:
                    print(f"\nFAILED {name}: {err}")
            return 1 if failed else 0

        if args.expr:
            name, meta, model = "(expression)", {}, TrackA(args.expr)
        elif args.entry:
            path = Path(args.entry)
            path = path if path.is_absolute() else Path.cwd() / path
            name = path.name
            meta, model = load_entry(path)
        else:
            ap.print_help()
            return 2
        res = run_protocols(model, cols)
        versus = None
        if args.against:
            other = run_protocols(load_entry(ROOT / "entries" / args.against)[1], cols)
            versus = (args.against, compare(res, other))
        if args.json:
            print(json.dumps({"entry": name, "track": model.track, "inputs": model.inputs,
                              "complexity": model.complexity, **public(res),
                              "against": {"entry": versus[0], **versus[1]} if versus else None}, indent=1))
        else:
            print(report(name, meta, model, res, versus))
        return 0
    except ExpressionError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
