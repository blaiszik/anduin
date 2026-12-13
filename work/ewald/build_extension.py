"""Assign oxidation states and radii to chalcogenide ABX3 rows by the paper's own procedure
(upstream/PredictPerovskites.py, unmodified), then write draft extension rows.

Run from the repository root:  python work/ewald/build_extension.py
Labels and evidence are from Turnley, Agarwal & Agrawal, Mater. Horiz. 2024 (10.1039/d4mh00689e),
Table S4: only compounds whose Materials Project lowest-energy structure AND the ICSD entry agree
on one structure type. DP = distorted (corner-sharing) perovskite -> 1; NL = needle-like
NH4CdCl3-type (edge-sharing) and Hex = hexagonal BaNiO3-type (face-sharing) -> -1.
"""
import os, sys, tempfile, shutil
import pandas as pd

root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
tmp = os.path.join(root, 'work', 'ewald', '_upstream_run')  # scratch copy inside the seat; not committed
os.makedirs(tmp, exist_ok=True)
shutil.copy(os.path.join(root, 'data', 'shannon_radii.csv'), os.path.join(tmp, 'Shannon_Effective_Ionic_Radii.csv'))
shutil.copy(os.path.join(root, 'data', 'electronegativities.csv'), tmp)
for f in ('PredictPerovskites.py', 'make_radii_dict.py'):
    shutil.copy(os.path.join(root, 'upstream', f), tmp)
os.chdir(tmp); sys.path.insert(0, tmp)
from PredictPerovskites import PredictABX3

SRC = '10.1039/d4mh00689e'
rows = [  # compound, label, structure (MP / ICSD per Turnley 2024 Table S4)
    ('BaZrS3', 1, 'DP'), ('BaHfS3', 1, 'DP'), ('CaZrS3', 1, 'DP'), ('CaHfS3', 1, 'DP'),
    ('SrHfS3', 1, 'DP'), ('LaScS3', 1, 'DP'), ('LaLuS3', 1, 'DP'), ('GdScS3', 1, 'DP'),
    ('NdScS3', 1, 'DP'), ('CeScS3', 1, 'DP'), ('YScS3', 1, 'DP'), ('TbScS3', 1, 'DP'),
    ('PrScS3', 1, 'DP'), ('DyScS3', 1, 'DP'),
    ('BaSnS3', -1, 'NL'), ('PbZrS3', -1, 'NL'), ('PbHfS3', -1, 'NL'), ('PbSnS3', -1, 'NL'),
    ('SrSnS3', -1, 'NL'), ('BaTiS3', -1, 'Hex'), ('BaNbS3', -1, 'Hex'), ('BaTaS3', -1, 'Hex'),
    ('CsTaS3', -1, 'Hex'),
]
desc = {'DP': 'distorted corner-sharing perovskite; MP lowest-energy and ICSD agree (Turnley 2024 Table S4)',
        'NL': 'needle-like NH4CdCl3-type, edge-sharing; MP lowest-energy and ICSD agree (Turnley 2024 Table S4)',
        'Hex': 'hexagonal BaNiO3-type, face-sharing; MP lowest-energy and ICSD agree (Turnley 2024 Table S4)'}
CHI = {l.split(',')[0]: float(l.split(',')[1]) for l in open(os.path.join(root, 'data', 'electronegativities.csv')) if l.strip()}
out = []
for comp, lab, st in rows:
    p = PredictABX3(comp)
    A, B, X = p.pred_A, p.pred_B, p.X
    out.append(dict(compound=comp, label=lab, split='extension', A=A, B=B, X=X,
                    nA=p.nA, nB=p.nB, nX=p.nX, rA=p.rA, rB=p.rB, rX=p.rX,
                    chiA=CHI[A], chiB=CHI[B], chiX=CHI[X],
                    tau=p.tau, t=p.t, st=st))
df = pd.DataFrame(out)
print(df.to_string())
pass

# Round radii the way data/abx3.csv has them: where the same ion (element, charge) on the same
# site already appears among the 576, reuse that rounded value (the paper's rounding is not a
# single float rule: Y3+ 1.075 -> 1.08 but Sc3+ 0.745 -> 0.74); otherwise round half up.
from decimal import Decimal, ROUND_HALF_UP
ref = pd.read_csv(os.path.join(root, 'data', 'abx3.csv'))
seen = {}
for site in ('A', 'B'):
    for (el, n), g in ref.groupby([site, 'n' + site]):
        seen[(site, el, int(n))] = sorted(set(g['r' + site]))
def r2(site, el, n, r):
    v = seen.get((site, el, int(n)))
    if v and len(v) == 1:
        return v[0], 'abx3'
    return float(Decimal(str(r)).quantize(Decimal('0.01'), ROUND_HALF_UP)), 'halfup'
src = []
for i, row in df.iterrows():
    for site in ('A', 'B'):
        v, how = r2(site, row[site], row['n' + site], row['r' + site])
        df.loc[i, 'r' + site] = v
        src.append(f"{row['compound']}:{site}={row[site]}{row['n'+site]}+ {how}")
df['rX'] = df['rX'].round(2)
print('\n'.join(src))
df['doi'] = SRC
df['evidence'] = df['st'].map(desc)
df['added_by'] = 'Ewald'
df['checked_by'] = ''
cols = 'compound,label,split,A,B,X,nA,nB,nX,rA,rB,rX,chiA,chiB,chiX,doi,evidence,added_by,checked_by'.split(',')
df[cols].to_csv(os.path.join(root, 'data', 'extension', 'extension.csv'), index=False)
shutil.rmtree(tmp)
