"""Kiefer check of the Karmarkar relaxation (methods/karmarkar-bound/bound.py).

1. Integer designs: relaxed F_r at x = design indicator must equal the frozen scorer's per_regime F_r.
2. Gradient: analytic Fgrad vs central finite differences at a random interior point.
Read-only. One process. Usage: python methods/kiefer-bound-check/check.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "methods" / "karmarkar-bound"))
import numpy as np
import bound as B
from gauge.model import Model

m = B.m
Gs = ["A", "B", "C"]
for path in sorted((ROOT / "solutions").glob("*.json")):
    doc = json.loads(path.read_text())
    if doc.get("author") == "example":
        continue
    x = np.zeros(3 * B.n)
    for g in doc["gauges"]:
        x[3 * g["site"] + Gs.index(g["grade"])] = 1.0
    r = m.evaluate([(g["site"], g["grade"]) for g in doc["gauges"]])
    relaxed = {reg: B.Fgrad(reg, x)[0] for reg in B.R}
    scorer = r["per_regime"]
    diff = max(abs(relaxed[k] - scorer[k]) for k in B.R)
    print(f"{path.name:<32} relax-vs-scorer max |diff| = {diff:.2e}   scorer low={scorer['low']:.6f}")

rng = np.random.default_rng(0)
x = rng.uniform(0, 0.3, 3 * B.n)
for reg in B.R:
    F, g = B.Fgrad(reg, x)
    idx = rng.choice(3 * B.n, 6, replace=False)
    worst = 0.0
    for j in idx:
        h = 1e-6
        e = np.zeros_like(x); e[j] = h
        fd = (B.Fgrad(reg, x + e)[0] - B.Fgrad(reg, x - e)[0]) / (2 * h)
        worst = max(worst, abs(fd - g[j]) / max(1e-9, abs(fd)))
    print(f"gradient {reg}: max relative error over 6 coords = {worst:.2e}")
