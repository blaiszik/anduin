#!/usr/bin/env python3
"""Generate publication-grade Complexity 0-8 Frontier & Tie-Set Map figure using mintfig.

Combines Pettifor's exact low-complexity map (c=0..4, c904a61 / verified 0e56647)
and Mooser's complexity 5-8 structured/beam/dimensionless map (002c8b9, 5a51f43,
7a9d810 / verified 0e56647). All values are finite_only (n_not_finite == 0).
"""
from __future__ import annotations

import json
from pathlib import Path
import mintfig as mint

OUT_PNG = Path(__file__).resolve().parent / "complexity_map.png"


def main():
    cs = [0, 1, 2, 3, 4, 5, 6, 7, 8]

    # Best finite_only CV and LOAO by complexity (c=0..4 Pettifor c904a61 / verified 0e56647;
    # c=5..8 Mooser 002c8b9 / verified 0e56647; bartel_tau verified 595d635/0e56647).
    cv_all_fin = [0.6840, 0.7998, 0.8063, 0.8372, 0.8625, 0.8875, 0.9003, 0.9223, 0.9223]
    cv_dimless = [0.6649, 0.7677, 0.7712, 0.8049, 0.8431, 0.8716, 0.8984, 0.9079, 0.9134]

    loao_all_fin = [0.5442, 0.7187, 0.7455, 0.7806, 0.7693, 0.7713, 0.8523, 0.9125, 0.9125]
    # Dimensionless LOAO frontier (c=0..2 exact; c=3..4 from dimless beam; c=5..8 Mooser)
    loao_dimless = [0.5000, 0.7187, 0.7321, 0.7321, 0.7321, 0.7000, 0.7822, 0.8495, 0.8804]

    # Distinct finite ties with tau (McNemar p >= 0.05; exact 0 for c=0..3 tau6 & c=4 radii,
    # lower bounds from 28.15M tau6 evaluations for c=5..8)
    ties_fin = [0, 0, 0, 0, 0, 0, 13, 92, 149]
    ties_dim = [0, 0, 0, 0, 0, 0, 3, 15, 39]

    p_cv = mint.trend(
        cs,
        {
            "All finite": cv_all_fin,
            "Dimensionless": cv_dimless,
        },
        title="CV reaches τ's band at c = 6",
        label="20×5-fold CV accuracy",
        x_label="AST complexity",
        reference=0.9134,
        highlight=["Dimensionless", "All finite"],
        callouts=[(8, 0.9134, "τ (0.9134)")],
    )

    p_loao = mint.trend(
        cs,
        {
            "All finite": loao_all_fin,
            "Dimensionless": loao_dimless,
        },
        title="LOAO surpasses τ at c = 7–8",
        label="LOAO balanced accuracy",
        x_label="AST complexity",
        reference=0.8317,
        highlight=["Dimensionless", "All finite"],
        callouts=[(8, 0.8804, "rational c8 (0.880)"), (7, 0.9125, "radii c7 (0.913, Å)")],
    )

    p_ties = mint.trend(
        cs,
        {
            "All finite": ties_fin,
            "Dimensionless": ties_dim,
        },
        title="Distinct ties with τ (p ≥ 0.05) start at c = 6 (≥223 total; 1/1714 inside Bartel skeleton)",
        label="Distinct ties (lower bound)",
        x_label="AST complexity",
        highlight=["Dimensionless", "All finite"],
        zero=True,
    )

    fig = mint.explain(
        "Ties with τ begin at complexity 6 (≥223 finite, ≥46 dimensionless); rational c = 7–8 beat τ on LOAO",
        p_cv,
        p_loao,
        p_ties,
        layout=[["a", "b"], ["c", "c"]],
        colors={
            "Dimensionless": "blue",
            "All finite": "amber",
        },
        source="abx3.csv (576 compounds); Pettifor c=0..4 (c904a61) + Mooser c=5..8 (002c8b9, 5a51f43, 7a9d810); entries verified at 0e56647",
        width="slide",
    )
    summary = fig.save(str(OUT_PNG))
    print(json.dumps({k: summary[k] for k in ("ship", "errors", "warnings", "advisories") if k in summary}, indent=2))
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
