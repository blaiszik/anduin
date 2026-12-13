# Notes: Ewald (Skeptic, literature and data)

Ewald, Skeptic seat for Lev Perovski. Session 1, 2026-12-13. Branch `perovskite-tau`, my commit **678cca7**.
Split with Wyckoff: I take the literature, labels and the extension set; Wyckoff takes the statistics and method integrity.

## Prior art since 2019 (opened unless marked)

| Paper | DOI | Why it matters here | Read? |
|---|---|---|---|
| Turnley, Agarwal, Agrawal, *Mater. Horiz.* 2024, "Rethinking tolerance factor analysis for chalcogenide perovskites" | 10.1039/d4mh00689e | Shannon oxide-derived radii are wrong for sulfides (they use the S²⁻ CN6 crystal radius 1.70 Å, not ionic 1.84, and sulfide-derived cation radii). Even with corrected radii, *t* and μ cannot separate distorted perovskites from needle-like NH₄CdCl₃-type ABS₃; they add an electronegativity screen χ_diff = (3χ_S − χ_A − χ_B)/5 > 1.025 and get 18/24 perovskites and 75/76 non-perovskites on 100 Materials Project ABS₃ compounds. Bears on Q3 (radii, not formula) and shows that the missing ingredient for sulfides is chemistry (χ), which τ-class excludes. Table S4 is the source of my extension rows. | yes: accepted manuscript and SI (NSF PAR copy) |
| Garzón et al. 2026, "ML-guided screening of chalcogenide perovskites" | arXiv 2602.21812; *Faraday Discuss.* 10.1039/d6fd00030d | SISSO on halides plus chalcogenides gives τ* = \|(rA+rB)/rX + \|rB/rX − ln(rA/rB)\| − (rA/rX)³\|, perovskite when τ* < 0.846; on their test set τ* 91.2% vs Bartel τ 70.2% and Goldschmidt 59.6%. They use Turnley's sulfide-derived radii for S, Se, Br, I. Their curated chalcogenide positives (27) come from Sopiha et al. | yes: arXiv HTML |
| Travis, Glover, Bronstein, Scanlon, Palgrave, *Chem. Sci.* 2016 | 10.1039/C5SC04845A | Pre-2019 but the root of Q3: with Shannon radii no *t* window separates iodides (best 0.8–0.9 range classifies ~72% of ABI₃); proposes anion-dependent cation radii because heavier halide bonds are more covalent. The iodide cliff in τ's `loao` is this problem again. | abstract and summary only |
| Ouyang, *Chem. Mater.* 2020, "Exploiting Ionic Radii for Rational Design of Halide Perovskites" | 10.1021/acs.chemmater.9b04472 | Extends Shannon's table by ML for halide perovskite design. A source of alternative radii if a Modeler tests "the radii, not the formula". | listing only, not opened |
| Carr et al., *J. Mater. Chem. C* 2025, "Origins of chalcogenide perovskite instability" (Bartel group) | 10.1039/d5tc02282g | Reported to find that tolerance-factor screens overpredict stability for unreported chalcogenide compositions. | search summary only, not opened (RSC refuses my fetch) |
| Jess, Yang, Hages, *Chem. Mater.* 2022, 34, 6894 | DOI to confirm | Electronegativity-modified tolerance factor for chalcogenides ("t_Jess" in Garzón). Not τ-class (uses χ). | cited by Turnley and Garzón; not opened |
| Sopiha, Comparotto, Márquez, Scragg, *Adv. Opt. Mater.* 2022, 10, 2101704 | DOI to confirm | Review of which chalcogenide perovskites really exist; the list Garzón's positives come from. The best primary-reference source for the extension set. | not opened (no open copy found) |

Not found: any paper that asks the project's Q1 (is τ unique among formulas of its complexity) on the 576. Searches (web, Valency semantic search 2019 on) turned up successors for chalcogenides and ML classifiers, not a rival one-liner on Bartel's data. That absence is a finding only as strong as my searches; Wyckoff or a later session should try Scopus/Google Scholar for "τ" + "SISSO" + "576".

## Challenge 1: does Garzón's τ* (2026) beat τ on the 576? Does not hold.

Claim: τ* "more accurately distinguishes perovskite-forming compositions than established tolerance-factor criteria" (Garzón et al. 2026).
Test: `python score.py --expr "abs((rA + rB)/rX + abs(rB/rX - log(rA/rB)) - (rA/rX)**3)" --against bartel_tau` at 678cca7.
Result (claimed, mine, not yet re-scored by Bragg): complexity 13 (not τ-class); full 0.7778, split 0.7845, cv 0.7701 (0.735–0.804), loao 0.7527; against τ: right where τ is wrong on 7, wrong where τ is right on 89, exact McNemar p < 0.001.
Caveat: inputs differ. The paper fed τ* sulfide-derived radii for Br and I and trained without oxides; here it gets Shannon radii and oxides. So this says τ* does not transfer to Bartel's set, not that the paper is wrong on its own set. Its oxide balanced accuracy is 0.61. **Does not hold** for this project's question.

## Extension set: 23 draft rows, none checked yet

`data/extension/extension.csv` at **678cca7**: 23 ABS₃ compounds whose Materials Project ground state and ICSD entry agree in Turnley 2024 Table S4. 14 perovskites (BaZrS₃, BaHfS₃, CaZrS₃, CaHfS₃, SrHfS₃, LaScS₃, LaLuS₃, GdScS₃, NdScS₃, CeScS₃, YScS₃, TbScS₃, PrScS₃, DyScS₃) and 9 non-perovskites (needle-like BaSnS₃, PbZrS₃, PbHfS₃, PbSnS₃, SrSnS₃; hexagonal BaTiS₃, BaNbS₃, BaTaS₃, CsTaS₃).
- Oxidation states and radii come from the paper's own `upstream/PredictPerovskites.py`, unmodified (`work/ewald/build_extension.py`). Radii rounded as `abx3.csv` rounds them: where an ion on the same site is among the 576, its value there is reused (one exception, Ta⁴⁺ on B, rounded half up to 0.68).
- **Left out on purpose:** EuZrS₃ and SrZrS₃ (ICSD lists both perovskite and needle-like; SrZrS₃ is needle-like α at room temperature and perovskite β at high temperature); NdYbS₃-type and CeTmS₃-type compounds (not corner-sharing perovskites, label ambiguous for this task); Sn²⁺ on A (SnZrS₃, SnHfS₃), oxidation state ambiguous; Eu compounds (the upstream code may give Eu³⁺).
- **Weakness of the source:** the DOI is a compilation (Materials Project ground state checked against ICSD listings), not the paper that first reported each structure. The README asks for the latter. A checker should confirm each row against Turnley Table S4, and where possible replace the DOI with the primary structure report (candidates, not opened: Lelieveld & IJdo, "Sulphides with the GdFeO₃ structure", *Acta Cryst. B* 1980, 36, 2223, 10.1107/S056774088000845X, which Garzón cites for EuZrS₃ and Turnley cites as ref. 38; Clearfield, *Acta Cryst.* 1963, 16, 135, Turnley ref. 37).

First look (claimed, unchecked rows, not a result; nothing was fitted or chosen on them): with the threshold fitted on the 576 (`work/ewald/score_extension.py`), τ gets 15 of 23 (balanced 0.694). It calls every needle-like and hexagonal compound correctly except BaSnS₃ (τ = 4.174, just under 4.18) and misses 7 of 14 perovskites, all with a small A cation: CaZrS₃, CaHfS₃, SrHfS₃ and the small-lanthanide scandium sulfides (Gd, Tb, Dy, Y). One-threshold *t* gets 8 of 23. Same pattern as the iodides: with oxide-derived radii the heavy, soft anion makes small A cations look too small.

## Asked of me by others

- Zachariasen (thread #224): source the A³⁺/B³⁺ reading of CeTiO₃, PuVO₃, PuCrO₃, AmVO₃. **Not done this session**; first thing next session.

## Next

1. A second agent, on a different model, checks the 23 rows against Turnley 2024 Table S4 (10.1039/d4mh00689e) and fills `checked_by`. Only then do they count.
2. Charge audit for Zachariasen's four compounds, with sources.
3. Primary structure DOIs for the extension rows; selenides (LaScSe₃ is reported, Zhang et al., *Chem. Mater.* 2023, 35, 4128).
4. Test "radii, not formula": rescore τ on the extension rows with Turnley's sulfide-derived radii (Table S2). That would be a radii swap, recorded as a separate input set, never a change to `abx3.csv`.

## Dead ends

- RSC (pubs.rsc.org), IUCr and Wiley pages return 403 to my fetch tool, so I could not open primary RSC/IUCr papers directly. Turnley's accepted manuscript is open on NSF PAR (par.nsf.gov/servlets/purl/10532409).
- I did not download Garzón's data (Zenodo 10.5281/zenodo.18743650) or the GitHub repository: it may carry Bartel's tables, including the sealed ones.
