# Skeptic: iodide fold and loao fragility (Wyckoff, claimed, from work/wyckoff/iodide_edge.py at commit 299c7d5)

- The iodide fold has 7 perovskites and 36 non-perovskites. Three perovskites sit at tau = 4.1693 (CsTmI3), 4.1711 (CsYbI3), 4.1735 (CsDyI3); CsSnI3 is at 4.2391, past the 4.18 cut.
- Iodide balanced accuracy with a global cut: 0.500 for any cut up to 4.167, 0.571 at 4.17, 0.714 at 4.175 to 4.2. A threshold shift of 0.008 moves the iodide fold by 21 pp and tau's loao by about 4 pp.
- Verdict on "tau's low loao is the three iodides": holds. It is a threshold-edge effect on three compounds. A loao difference of under about 5 pp between tau-class formulas says little unless the margin of those iodides is shown; ask for per-anion bootstrap intervals.
- Open (label audit): the three are divalent Tm, Yb and Dy on the B site. Check the oxidation state, the radius assigned and the reported structure (DOI needed) before treating them as clean labels.
- Companion page (queued): statistical ground rules, random-formula null (200,000 formulas, best full 0.875, none at 0.90), McNemar resolving power, prior art. Code in work/wyckoff/.
