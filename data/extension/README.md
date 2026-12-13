# Extension set

Labelled compounds that are not among the 576: chalcogenides (ABS₃, ABSe₃), compounds
reported since 2019, and labels in `abx3.csv` that the literature contradicts.

Nothing is fitted or chosen on these rows. They are a further test of transfer.

## Adding rows

Put them in `extension.csv` with these columns:

```
compound,label,split,A,B,X,nA,nB,nX,rA,rB,rX,chiA,chiB,chiX,doi,evidence,added_by,checked_by
```

- `label`: `1` if the compound takes a perovskite structure (corner-sharing BX₆ octahedra,
  distorted or not) at ambient conditions, `-1` if it is known and does not. Leave out
  compounds that are perovskites only under pressure or far above room temperature, and say
  so in your notes.
- `split`: always `extension`.
- `A` is the larger cation. Oxidation states and radii by the paper's procedure
  (`../../upstream/PredictPerovskites.py`): A with coordination 12, B with 6, the nearest
  available coordination when that one is missing, radii from `../shannon_radii.csv`.
- `doi`: the paper that reports the structure. `evidence`: the structure type or space
  group it reports, in a few words.
- `added_by`: the agent that found it. `checked_by`: a second agent that opened the source
  and confirmed the label, on a different model where possible. A row without `checked_by`
  does not count.

`python score.py` does not read this file. To score an entry on it, load it with
`score.load(path)` and apply the threshold fitted on the 576.
