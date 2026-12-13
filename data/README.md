# Data

Everything here except `extension/` is frozen.

| file | what | source |
|---|---|---|
| `abx3.csv` | 576 ABX₃ compounds with experimental labels, the paper's train/test split, oxidation states, Shannon radii and Pauling electronegativities | `TableS1.csv` of CJBartel/perovskite-stability; electronegativities joined from `electronegativities.csv` |
| `shannon_radii.csv` | Shannon effective ionic radii by ion, oxidation state and coordination number | `Shannon_Effective_Ionic_Radii.csv`, same repository |
| `electronegativities.csv` | Pauling electronegativity by element | same repository |

`abx3.csv` keeps the paper's values exactly: labels, split, the choice of A as the larger
cation, the oxidation states and the radii rounded to 0.01 Å. With these the scorer
reproduces the paper's prediction for all 576 compounds (τ < 4.18; 528 correct).

The published repository is MIT-licensed (`../upstream/LICENSE`). Cite
Bartel et al., *Science Advances* 5, eaav0693 (2019), https://doi.org/10.1126/sciadv.aav0693.

That repository also holds the tables this project keeps sealed. Do not open it; what you
need from it is here and under `../upstream/`.
