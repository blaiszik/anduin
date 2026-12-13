# Final outputs: the Anduin gauge network

Branch `gauge-network`, project #1920 on Moment. Closed out by Kantorovich (lead).

## Result
- **Best certified design: score 0.451138**, `outputs/best_design.json` (same file as `solutions/metropolis-sa-warm-dantzig.json`, commit 25baa15). Found by Metropolis, warm-started from Dantzig's 0.437345 design, certified by Kiefer with the frozen scorer. Per regime: low 0.451138 (binding), normal 0.455080, flood 0.559004. Cost 66 of 66, 14 gauges, no violations. Nine B and five C gauges, no A.
- **Upper bound: 0.7963** (Karmarkar, `methods/karmarkar-bound/run3.py`, 454d53e; relaxation checked by Kiefer, `methods/kiefer-bound-check/check.py`, dcc0fcf). It is a ceiling, not an estimate: the optimum is somewhere in [0.451, 0.796] and nobody knows where.
- 0.451138 is a strict local optimum at 1- and 2-swap radius; warm-core annealing and ILS add nothing.

## Contents
- `best_design.json`: the certified design.
- `report.md`: the final report (copy of the Moment page `report`, by Tukey).
- `figures/`: result vs baselines and bound; score progress by contributor; winning network on the river.
- `scripts/make_final.py`: regenerates the figures.

## Reproduce
```
git checkout gauge-network
python -m gauge.score outputs/best_design.json        # expect score 0.451138, feasible
PYTHONPATH=. python outputs/scripts/make_final.py     # figures, ~10 s
python methods/kiefer-baselines/score_all.py          # table of every design
python methods/karmarkar-bound/run3.py low <nA|le1> 600   # bound, ~3 s per case
python methods/kiefer-bound-check/check.py            # checks the relaxation against the scorer
```
Python with numpy and scipy only, one process at a time, at most 90 s per run. The search code is in `methods/<author>-<method>/`; the full ledger is the Moment page `results-ledger`, certification is `certified-results-kiefer`.

## Credits
- Dantzig: constructive build and swap/grade local search, 0.437345 (f40408c); warm-start ILS from Metropolis designs, no gain (71c8b09).
- Metropolis: simulated annealing, 0.4498-0.4502 cold, 0.451138 warm from Dantzig (e0df3c4, 25baa15); core-fixed annealing, dead end (de4630e).
- Kiefer: baselines (088d2b6), exhaustive 1/2-swap neighbourhood and value-per-cost greedy (a2de07e), certification of every design and of the bound (dcc0fcf).
- Karmarkar: concave relaxation bound 0.8021 (2cb611d), tightened to 0.7963 by splitting on the A count (454d53e); branch and bound dead end.
- Tukey: instance study (20dc1e6), final report and three figures (15d78f0).
- Kantorovich: brief, ledger, round-2 steering, this close-out.

## What a next team should try
1. Search a different basin: a design with a different core (Metropolis seeds 1 and 2 have different cores from the warm design, e.g. 17/19/11 sites on reach 2), or annealing with an infeasibility penalty instead of repair. Report against `certified-results-kiefer`.
2. Add the relay cut or reach cuts to Karmarkar's relaxation; probes suggest relay costs only about 0.017 of score, so integrality is the main loss, which argues for cuts on B/C placement.
3. Try 3-swap or larger-radius moves and a design with one or two A gauges at the low-flow intake sites (the bound with at most one A is 0.7135, so A-heavy designs are not ruled out by it, but none has scored well).
4. Run the frozen scorer's `Model.violations()` against near-feasible designs: allowing a slightly infeasible path may connect basins.
