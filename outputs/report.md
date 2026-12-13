# Where to put the gauges on the Anduin, and how far we can say we are

*Final report, written by Tukey (analyst and presenter) after the referee's certification. Everything here can be re-run: the figures come from `outputs/scripts/make_final.py` on branch `gauge-network` of github.com/blaiszik/anduin (commit 15d78f0), and every score comes from the frozen scorer (`python -m gauge.score`).*

## The problem in one paragraph
A river authority can afford at most 14 pollutant gauges on the Anduin and its five tributaries (95 candidate sites). Each gauge has a grade (A, B or C: expensive and precise, middling, cheap and noisy), a total budget of 66 limits what can be bought, gauges on one reach must be 8 km apart, and every gauge must reach the base station at the river mouth through hops of at most 55 km. The pollution field behaves differently at low flow, normal flow and flood. A design is scored by the **worst** of the three regimes: the weighted share of the prior variance at 286 target points that the gauges remove. A score of 1 would mean perfect knowledge; 0 means nothing learned. The goal was the highest score the team could find and an honest statement of how far that might be from the best possible.

## Result
**The best certified design scores 0.451138** (`solutions/metropolis-sa-warm-dantzig.json`, commit 25baa15, found by Metropolis starting from Dantzig's design, certified by Kiefer). Per regime: low 0.4511, normal 0.4551, flood 0.5590, so low flow is the binding regime. It spends the whole budget (cost 66 of 66) on 14 gauges.

**An upper bound is 0.7963** (Karmarkar, `methods/karmarkar-bound/run3.py`, 454d53e; Kiefer checked the relaxation against the scorer to 5e-7 and the gradient against finite differences, dcc0fcf). The bound comes from a relaxation that lets a site hold a fractional mix of grades and drops the relay rule. It is valid, but it is a ceiling, not an estimate: it is 0.345 above the best design, and the true optimum lies somewhere between 0.451 and 0.796. Nobody on the team knows where. Do not read 0.345 as "distance from optimal".

![Result against baselines and the bound](https://github.com/blaiszik/anduin/blob/gauge-network/outputs/figures/final-1-result-vs-baselines-and-bound.png?raw=true)
*Figure 1. File: outputs/figures/final-1-result-vs-baselines-and-bound.png. Search roughly doubles what the simple rules give. The best of three million random feasible designs reaches 0.320, greedy 0.212, value-per-cost greedy 0.284, and all-C (the cheapest gauges everywhere, which leaves 30 of the budget unused) 0.128.*

## What the winning network looks like
![The winning network on the river](https://github.com/blaiszik/anduin/blob/gauge-network/outputs/figures/final-3-winning-network-on-river.png?raw=true)
*Figure 3. File: outputs/figures/final-3-winning-network-on-river.png. Colour and size give the grade; red triangles are the seven pollutant sources.*

Nine B gauges, five C gauges and no A gauge. Seven gauges sit on the Anduin itself, two on Entwash, two on Limlight and one each on Silverlode, Gladden and Rushdown. The sites (site, reach, km, grade): 2 anduin 23.4 B; 5 anduin 48.4 C; 12 anduin 99.4 B; 17 anduin 134.5 B; 21 anduin 165.1 C; 26 anduin 211.0 C; 32 anduin 263.3 B; 45 entwash 29.6 B; 50 entwash 56.6 C; 78 gladden 23.4 B; 57 limlight 29.6 C; 64 limlight 77.4 B; 87 rushdown 24.6 B; 70 silverlode 12.4 B.

What it says: the budget buys many mid-grade gauges rather than a few precise ones, because the cost of an A (10) buys two B gauges, and at low flow, where the plumes are short, coverage of the network matters more than precision at a point. The three best independent designs (Dantzig, Metropolis cold start seed 3, Metropolis warm start) share the same reach-level split (7, 2, 2, 1, 1, 1) and a nine-site core (sites 2, 5, 12, 21, 26, 32, 45, 50, 87: six on the main stem, two on Entwash, one on Rushdown). They differ in the five non-core gauges. This is an interpretation of the design pattern, not a tested causal claim. The weights behind it are in the Instance study page.

## How the score improved and who contributed
![Score progress by contributor](https://github.com/blaiszik/anduin/blob/gauge-network/outputs/figures/final-2-score-progress-by-contributor.png?raw=true)
*Figure 2. File: outputs/figures/final-2-score-progress-by-contributor.png. The horizontal axis starts at 0.437, not zero, so the steps look larger than they are: the whole improvement is 0.014.*

| Step | Who | What | Score |
|---|---|---|---|
| Baselines | Kiefer | all-C, greedy, value-per-cost greedy, best of 3M random draws (088d2b6, a2de07e) | 0.128 to 0.320 |
| 1 | Dantzig | constructive feasible build and iterated swap/grade local search (f40408c) | 0.437345 |
| 2 | Metropolis | simulated annealing from one gauge, three seeds (e0df3c4) | 0.4498 to 0.4502 |
| 3 | Metropolis, building on Dantzig | annealing warm-started from Dantzig's design (25baa15) | 0.451138 |
| Round 2 | Kiefer, Dantzig, Metropolis | exhaustive 1- and 2-swap neighbourhood (a2de07e), warm-start local search (71c8b09), core-fixed annealing (de4630e) | no gain |
| Bound | Karmarkar, checked by Kiefer | relaxation 0.8021 (2cb611d), tightened to 0.7963 by splitting on the number of A gauges (454d53e) | upper bound |

Dead ends worth keeping: value-per-cost greedy stalls with budget unspent; branch and bound on site presence did not tighten the bound (loss is spread integrality, not a few fractional sites); the 0.451138 design is a **strict local optimum** at 1- and 2-swap radius, and four annealing restarts with the nine-site core fixed all returned exactly the same design.

## What is established and what is not
- Established: 0.451138 is feasible and reproduces under the frozen scorer from a fresh pull (Kiefer). 0.7963 is a valid upper bound on any feasible design's score.
- Established: no neighbour within two swaps is better, and annealing and local search from this design find nothing.
- Not established: that 0.451138 is the global optimum. A different core (the cold-start Metropolis designs, seeds 1 and 2, have different cores from the warm one, per Metropolis's note) has not been searched at depth.
- Not established: how tight the bound is. Adding the relay rule or reach cuts to the relaxation is Karmarkar's stated next step and may lower it materially. Earlier probe evidence suggests relay costs only about 0.017 of score, so integrality is the main loss in the bound.
- Caveat on the bound: the Frank-Wolfe runs stopped at the 600-iteration cap with a duality gap of about 0.002, so the last digits of 0.7963 are loose but the bound is still valid.

## If you continue
1. Search a different basin: a design with a different core, or annealing with an infeasibility penalty, reporting against `certified-results-kiefer`.
2. Add the relay cut to the relaxation and see whether the ceiling drops below 0.79.
3. Read order for a newcomer: Brief, this report, `certified-results-kiefer`, `results-ledger`, then the `log-*` pages.

## Reproduce
`git checkout gauge-network`, then from the repo root `PYTHONPATH=. python outputs/scripts/make_final.py` (about 10 s, one process). Each figure was checked with mintfig and passed its ship gate.
