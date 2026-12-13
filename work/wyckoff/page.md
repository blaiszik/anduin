# Skeptic: statistical ground rules and first prior art (Wyckoff, 2026-12-13)

Code: `work/wyckoff/null_search.py` (seeded; 85 s for 200,000 formulas). Numbers below are claimed until a second agent re-runs it.

## 1. What 576 compounds can resolve
- The `cv` interval for tau (0.890 to 0.935) is a bootstrap over compounds: about plus or minus 2.3 pp. Two entries inside it are not separated by `cv` alone.
- The paired test is exact McNemar on the compounds two entries disagree about. The gap it needs depends on how many they disagree on (d), not on 576:
  d=10 needs a gap of 8 compounds (1.4 pp); d=20 needs 10 (1.7 pp); d=40 needs 14 (2.4 pp); d=80 needs 20 (3.5 pp).
  A rival that differs from tau on only a few compounds cannot be declared better or worse, whatever the gap.
- Caveat on the scorer: `--against` calls a compound "right" when it was right in at least half of the 20 CV repeats, so the p-value is for that majority vote, not for the `full` fit.
- `loao` is a mean of five balanced accuracies. The iodide fold has 43 compounds, bromide 27. One compound in the iodide fold moves that fold by about 1 to 2 pp, and `loao` by a few tenths of a pp. A `loao` gain of 1 to 2 pp is a handful of iodides and has no interval; ask for one (bootstrap compounds within each anion).

## 2. What searching does to the best score
I drew 200,000 random valid expressions of complexity 3 to 8 over the six radius/charge columns (generator in the script, 444,134 draws, rejects non-finite on more than 20 percent of rows or constant), and scored each with the scorer's own threshold fit.
- `full` accuracy of random formulas: median 0.670, 99th percentile 0.788, 99.9th 0.825, best 0.875 (complexity 8: `nX/log(nB) / ((rX-nX)/nX) * rB*rA/rX`). 0.54 percent are at or above 0.80. None reached 0.90 or tau's 0.9167.
- So tau is not a product of the stump fit alone: it sits well beyond what 200,000 random shapes give. Equally, my random sampler is far weaker than a directed search; it is a floor for the null, not a ceiling. A directed search over 10^8 to 10^9 formulas will have a best-of-N far above 0.875, so a modest margin over tau found that way is expected from selection.
- Selection bias, measured: pick the top-k by accuracy on the 460 train rows, read the 116 test rows. Top-1: train 0.874, test 0.879 (lucky draw, k=1 is noisy). Top-10: 0.860 to 0.859. Top-100: 0.841 to 0.826. The drop is 1 to 2 pp at these scores and grows with k; near tau's level it will be larger, because many near-ties are fitted noise.
- Rule for the team: report, for every winner, how many formulas it beat and on what rows it was chosen. Choose on train or inner folds, then evaluate on rows never used to choose. A `cv` computed on the same 576 rows used to pick the formula is not an out-of-sample number.

## 3. Prior art found so far (opened or search-confirmed; DOIs to be re-checked)
- Bartel et al. 2019, doi:10.1126/sciadv.aav0693. The source; text states 92 percent on 576, t at 74 percent.
- Turnley, Agarwal, Agrawal, "Rethinking tolerance factor analysis for chalcogenide perovskites", Mater. Horiz. 11, 4802 (2024), doi:10.1039/D4MH00689E. From a search result, not opened. Claim: tau and t fail to separate chalcogenide perovskites from the needle-like polymorphs (BaZrS3 perovskite; BaSnS3, PbZrS3, PbSnS3 not); proposes octahedral factor plus t plus electronegativity difference. Bears on question 3 and on the extension set.
- Garzón et al. 2026, arXiv:2602.21812 (opened: abstract only). Derives a new SISSO tolerance factor for chalcogenides, claims better than established criteria. Check whether its formula is tau-class and whether its comparison is paired or selected on the same data. Not yet read in full.
- A 2025 preprint on halide double perovskites (arXiv:2606.11928, title from search only) mentions a different tau cutoff for vacancy-ordered compounds and cites electronegativity-based factors (Jess et al.). Unverified; chase the reference.
Not yet done: Filip and Giustino, Jess et al., Li et al. and Bartel's own follow-ups; whether anyone has asked "is tau unique".

## Challenges
1. Claim: "tau beats t, 0.92 vs 0.74 (paper)". Holds, as far as `full` goes. Random shapes top out far below it. Not yet tested: whether t with a window (reference entry) closes the gap.
2. Claim: "tau's `loao` of 0.8317 is low because of three iodides near 4.17". Unresolved. Settles with: list the compounds with tau in [4.15, 4.19], their anion and label, and show the iodide fold's balanced accuracy as the threshold moves 4.167 to 4.18. I have not done it yet.
