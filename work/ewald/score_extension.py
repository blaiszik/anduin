"""Score tau and Goldschmidt t on the draft chalcogenide rows, threshold(s) fitted on the 576.
Run from the repository root: python work/ewald/score_extension.py [csv]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
import score
path = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/extension/extension.csv')
base, ext = score.load(), score.load(path)
exprs = {'tau': 'rX/rB - nA*(nA - (rA/rB)/log(rA/rB))',
         't': '(rA + rX)/(sqrt(2)*(rB + rX))'}
for name, e in exprs.items():
    tree, cx, _ = score.parse_expression(e)
    thr, side = score.fit_stump(score.evaluate(tree, base), base['label'])
    v = score.evaluate(tree, ext)
    pred = score.apply_stump(v, thr, side)
    y = ext['label']
    print(f"{name}: threshold {thr:.4f} ({side}) acc {score.accuracy(pred, y):.3f} "
          f"bal {score.balanced_accuracy(pred, y):.3f}  n={len(y)} ({(y==1).sum()} perovskite)")
    wrong = [(c, round(float(x), 3), int(l)) for c, x, l, p in zip(ext['compound'], v, y, pred) if p != l]
    print('  wrong:', wrong)
