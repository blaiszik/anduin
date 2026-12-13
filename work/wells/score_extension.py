"""Mark checked_by=Wells on the 23 verified rows of data/extension/extension.csv and score all verified entries (thresholds fitted strictly on 576 abx3.csv)."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

ext_path = ROOT / "data" / "extension" / "extension.csv"
df = pd.read_csv(ext_path)
df["checked_by"] = "Wells"
df.to_csv(ext_path, index=False)

cols_576 = score.load()
cols_ext = score.load(ext_path)
y_ext = cols_ext["label"]

entries = [
    "bartel_tau",
    "mooser_rational_c7",
    "mooser_rational_c8",
    "mooser_rational_c6",
    "mooser_radii_loao_c7",
    "mooser_radii_cv_c7",
    "wells_pauling_rational",
    "wells_rational_packing",
    "wells_pure_geom_packing",
    "pettifor_tau6_c3_ratio",
    "pettifor_radii_c4_log",
    "goldschmidt_t",
]

print(f"Extension set: n={cols_ext['n']} (+{(y_ext==1).sum()} / -{(y_ext==-1).sum()}), all checked_by=Wells")
print(f"{'Entry':<26} {'C':>2} {'acc':>6} {'bal_acc':>7} {'TP':>3} {'FN':>3} {'TN':>3} {'FP':>3} | wrong compounds")
print("-" * 105)
for name in entries:
    meta, model = score.load_entry(ROOT / "entries" / name)
    state = model.fit(cols_576)
    pred = model.predict(state, cols_ext)
    acc = score.accuracy(pred, y_ext)
    ba = score.balanced_accuracy(pred, y_ext)
    tp = int(((pred == 1) & (y_ext == 1)).sum())
    fn = int(((pred == -1) & (y_ext == 1)).sum())
    tn = int(((pred == -1) & (y_ext == -1)).sum())
    fp = int(((pred == 1) & (y_ext == -1)).sum())
    wrong = list(cols_ext["compound"][pred != y_ext])
    print(f"{name:<26} {model.complexity:>2} {acc:>6.4f} {ba:>7.4f} {tp:>3} {fn:>3} {tn:>3} {fp:>3} | {', '.join(wrong)}")
