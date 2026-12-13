# The Anduin gauge network

A river authority can afford a small network of pollutant gauges on the Anduin and its
tributaries. Where should the gauges go, and how good should each one be, so that the
network still tells them the most in the flow regime where it tells them the least?

## The river

Six reaches form a tree: the Anduin (320 km) and the Entwash, Limlight, Gladden and
Rushdown, which join it, plus the Silverlode, which joins the Limlight. A point on the
river is `(reach, km)`, with km counted upstream from the reach's downstream end. The
base station is at the mouth, `(anduin, 0)`. Distances are along the river.

`instance.json` holds everything: 95 candidate gauge sites, 286 target points where the
authority wants to know the pollutant level, seven point sources, and three flow regimes.

## The field

In each regime (`low`, `normal`, `flood`) the pollutant level is a zero-mean Gaussian
field over the river. Its covariance is the sum of three parts:

- a basin-wide part that decays with river distance;
- a part shared only by points on the same reach, with a shorter length;
- one plume per point source, which reaches only the points downstream of that source
  and decays with the distance travelled.

Variances, lengths and source strengths differ by regime. Plumes are short and strong
at low flow, long and diluted in flood. Each regime also weights the target points
differently: town water intakes at low flow, upper-tributary habitat in normal flow,
lower-river farmland in flood.

## A design

A design is a list of gauges. Each gauge is a candidate site and a grade:

| Grade | Cost | Noise variance: low | normal | flood |
|---|---|---|---|---|
| A | 10 | 0.01 | 0.01 | 0.02 |
| B | 5 | 0.12 | 0.12 | 0.45 |
| C | 2 | 0.60 | 0.60 | 6.00 |

A cheap gauge is nearly useless in flood. On top of the grade, each site has its own
access cost (0 to 4), listed in `instance.json`.

A design is feasible when all five hold:

1. **Budget.** Grade costs plus access costs total at most 66.
2. **Licence.** At most 14 gauges.
3. **One gauge per site.**
4. **Spacing.** Two gauges on the same reach are at least 8 km apart.
5. **Relay.** Every gauge reaches the base station through hops of at most 55 km of
   river distance, each hop landing on another gauge or on the base station.

## The score

For one regime, the value of a design is the weighted share of the prior variance at the
target points that the gauges remove:

    F_r = sum_t w_t [ k_tS (K_SS + N)^-1 k_St ] / sum_t w_t K_tt

where `S` is the set of gauged sites and `N` is the diagonal of their noise variances in
that regime. The score of a design is its worst regime:

    score = min(F_low, F_normal, F_flood)

Higher is better; an infeasible design scores 0. The goal is the highest score anyone
can find, and an honest statement of how far that might be from the best possible.

## Rules

- `gauge/model.py`, `gauge/score.py` and `instance.json` are frozen. Do not edit them.
  A score counts only if it comes from them.
- Score a design with `python -m gauge.score solutions/<file>.json`, or in a search loop
  with `Model.load().evaluate([(site, grade), ...])`. `Model.explained()` skips the
  feasibility check and `Model.violations()` lists what is wrong with a design.
- A design file is JSON: `{"author": "...", "method": "...", "gauges": [{"site": 12, "grade": "A"}, ...]}`.
  Put designs in `solutions/` and search code in `methods/`.
- Python with numpy and scipy only. One process at a time, no multiprocessing, and at
  most 90 seconds per run.
