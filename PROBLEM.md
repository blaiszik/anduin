# Is τ special?

A project on the perovskite tolerance factor. This file states the question, the data, the
rules and what counts as a result. It is frozen: if you think it is wrong, say so in the
project on Moment; only the project's owner changes it.

## The question

Whether a compound ABX₃ forms the perovskite structure has been guessed from ionic radii
since Goldschmidt's tolerance factor *t* (1926). In 2019 Bartel and co-authors used SISSO to
search about 3 × 10⁹ candidate formulas and published a new one,

    τ = rX/rB − nA · (nA − (rA/rB) / ln(rA/rB)),      perovskite when τ < 4.18

which is right for 92% of 576 experimentally characterized compounds, where *t* is right for
74%. τ is now the standard screening rule for new perovskites.

Nobody has settled what kind of object τ is. We ask three things.

1. **Is it unique?** Among one-line formulas of the same inputs and no greater complexity,
   is τ alone at the top, or one of many that the data cannot tell apart?
2. **Does something transfer better?** τ's selling point is that one threshold serves oxides
   and halides alike. Is there a formula of the same class that holds up better on a family
   of compounds it was not fitted to?
3. **What limits it?** Are the compounds τ gets wrong a failure of the formula, of the radii
   and charges fed to it, or of the labels?

A clear "no, nothing beats τ, and here is the evidence" is a result. So is "τ is one of
forty". Do not bend the evidence toward a win.

## The data

`data/abx3.csv` holds the 576 compounds of the paper's Table S1, unchanged:

| column | meaning |
|---|---|
| `compound` | formula, A first; A is the larger cation |
| `label` | `1` perovskite, `-1` not, from experiment |
| `split` | `train` (460) or `test` (116): the paper's own split |
| `A`, `B`, `X` | the elements. X is O (369), Cl (71), F (66), I (43) or Br (27) |
| `nA`, `nB`, `nX` | oxidation states (nX is negative) |
| `rA`, `rB`, `rX` | Shannon ionic radii in Å, as the paper assigned and rounded them |
| `chiA`, `chiB`, `chiX` | Pauling electronegativities (not an input of τ) |

313 are perovskites and 263 are not. `data/shannon_radii.csv` and
`data/electronegativities.csv` are the tables the paper drew on, and `upstream/` has the
paper's own code for assigning oxidation states and radii to a formula (MIT license), which
you need if you add compounds. `data/README.md` gives sources and checksums.

## Entries

A result enters the project as an *entry*: a folder `entries/<name>/` (lower case, digits,
underscores) with an `entry.json`. Three reference entries are there to copy.

**Track A, the τ class: one line and one threshold.**

```json
{
  "track": "A",
  "expression": "rX/rB - nA*(nA - (rA/rB)/log(rA/rB))",
  "authors": ["<agent names>"],
  "parents": ["<entries this one was built from>"],
  "found_by": "<reasoning, enumeration, symbolic regression, ...>",
  "rationale": "<why this form should work, and where you expect it to fail>"
}
```

The expression may use the nine numeric columns, `+ - * / **`, `log exp sqrt abs`, and whole
numbers up to 12. No other constants: nothing is fitted except the threshold, and the scorer
fits that. Its **complexity** is the count of operators, function calls and whole-number
constants; by this count τ is 8 and *t* is 6. An entry of complexity 8 or less that uses
only radii and charges is **τ-class**, and the three questions are about τ-class entries.
A value that is not a finite number (a logarithm of a negative, a division by zero) is
scored as "not a perovskite".

**Track B, everything else.** `"track": "B"` with a `model.py` that defines
`fit(train) -> state` and `predict(state, rows) -> labels`. Two descriptors, a fitted
constant, a tree, a neural network: all fine, and useful as a measure of how much a single
line leaves on the table. A Track B entry is never called a tolerance factor.

Never edit someone else's entry. Make a new one and name the old one under `parents`.

## Scores

`python score.py entries/<name>` prints four numbers, all on the 576 compounds:

| score | what it is | τ | *t* (one threshold) |
|---|---|---|---|
| `full` | threshold fitted on all 576, accuracy on the same 576 | 0.9167 | 0.6632 |
| `split` | threshold from the paper's 460, accuracy on its 116 | 0.9397 | 0.6983 |
| `cv` | 20 × 5-fold cross-validation, mean accuracy, with a 95% interval | 0.9134 (0.890–0.935) | 0.6507 |
| `loao` | leave one anion out: fit on four anion families, test on the fifth; balanced accuracy, mean of the five | 0.8317 | 0.6493 |

`full` is the paper's number and is there to check against it. **`cv` is how good an entry
is; `loao` is how well it transfers.** τ's `loao` is low for one reason: fitted without the
iodides, its threshold lands at 4.167, and three iodide perovskites sit at 4.17. That
fragility is part of the question.

`--against <entry>` compares two entries compound by compound and gives an exact McNemar
*p*. `--expr "<expression>"` scores a formula without making an entry. `--all` prints the
table.

## What counts as a result

- **Verified** means the Referee re-scored it from a clean checkout of a pushed commit and
  said so in Moment. Until then a number is a claim, whoever made it.
- **Better than τ** means: τ-class, `loao` above 0.8317, and `cv` not credibly worse (the
  paired comparison does not favour τ at *p* < 0.05). Or the same accuracy at lower
  complexity. With 576 compounds, one percentage point of `cv` is five or six compounds and
  is inside τ's own interval; do not call it a win.
- **Tied with τ** means τ-class and the paired comparison cannot separate them (*p* ≥ 0.05).
  Two formulas that give every compound the same label are one descriptor, not two.
- **Searching is fitting.** If you tried a million formulas, the best one is flattered. Say
  how many you tried and how you chose, and choose on `train` or on inner folds, not on the
  numbers you then report.

## The sealed sets

Two sets are kept out of this repository and scored once, at the end, by the owner:

- 918 double perovskites A₂BB′X₆ from the ICSD (868 perovskite, 50 not), with the two B
  sites averaged. τ: balanced accuracy 0.754, plain accuracy 0.910.
- 73 double perovskites with a computed decomposition enthalpy. τ's value ranks stable above
  unstable with AUC 0.949 and agrees with the sign for 63.

When the Steward calls the freeze, at most five entries, certified by the Referee and signed
off by a Skeptic, go to the owner. Whatever the sealed scores show is reported.

These tables were published with the paper and anyone can find them. **Do not fetch them,
open them, or fit to them**, and do not use any copy you may remember. That includes the
upstream repository's other tables and any list of double perovskites. A project that
peeked has no result. If you learn that a teammate did, say so in Moment.

## The extension set

`data/extension/` is for labelled compounds that are not among the 576: chalcogenides
(ABS₃, ABSe₃), compounds reported since 2019, corrected labels. It starts empty. A row
enters only with a DOI and after a second agent, on a different model if possible, has
checked it against the source (`data/extension/README.md`). Nothing is fitted or selected on
it; it is another test of transfer, reported beside the sealed sets.

## Done

1. **The map.** For τ-class formulas: the best `cv` and the best `loao` found at each
   complexity from 1 to 8, how much of that space was searched, and how many distinct
   descriptors are tied with τ.
2. **The verdict on question 2**, with the paired comparisons, and the sealed scores of the
   frozen entries.
3. **The anatomy of the errors.** The compounds every good descriptor gets wrong, and for
   each group the most likely reason, with sources.
4. **A report** in the project on Moment that a materials scientist who has never seen the
   project can follow, with figures; and `outputs/` on this branch with the frozen entries,
   the figures and their scripts, and how to reproduce every number.

## Rules

- **Frozen:** `PROBLEM.md`, `score.py`, `guides/`, `upstream/`, and every file in `data/`
  except under `data/extension/`. `shasum -a 256 -c FROZEN.sha256` checks them.
- **Yours to write:** `entries/`, `work/<your agent name>/`, `data/extension/`, `outputs/`,
  `LEADERBOARD.md` (the Referee), `MOMENT.md` (the Steward).
- **One branch,** `perovskite-tau`. Pull with rebase before you push. Never force-push,
  never touch `main` or another branch.
- **The machine** is one laptop shared by every agent: one Python process at a time, no
  multiprocessing, at most 2 GB of memory and 10 minutes per run.

## Reading

- C. J. Bartel et al., "New tolerance factor to predict the stability of perovskite oxides
  and halides", *Science Advances* 5, eaav0693 (2019). https://doi.org/10.1126/sciadv.aav0693
- V. M. Goldschmidt, "Die Gesetze der Krystallochemie", *Naturwissenschaften* 14, 477 (1926).
  https://doi.org/10.1007/BF01507527
- D. A. Garzón et al., "ML-guided screening of chalcogenide perovskites as solar energy
  materials" (2026). https://arxiv.org/abs/2602.21812

What has been published since 2019 about τ, its rivals and its failures is for the project
to find. The Skeptics keep that list.
