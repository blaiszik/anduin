"""Verify all 23 rows of data/extension/extension.csv against frozen shannon_radii.csv and electronegativities.csv."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ext = pd.read_csv(ROOT / "data" / "extension" / "extension.csv")
abx3 = pd.read_csv(ROOT / "data" / "abx3.csv")
shannon = pd.read_csv(ROOT / "data" / "shannon_radii.csv")
chi_df = pd.read_csv(ROOT / "data" / "electronegativities.csv", header=None, names=["el", "chi"])

print(f"Overlap with abx3.csv: {set(ext['compound']) & set(abx3['compound'])}")
chi_map = dict(zip(chi_df["el"].str.strip(), chi_df["chi"].astype(float)))

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12}

# Parse shannon_radii.csv into (el, ox) -> {cn: [radii]}
rad = {}
for _, row in shannon.iterrows():
    ion = str(row["ION"]).strip()
    if " " in ion:
        el = ion.split(" ")[0]
    elif "+" in ion:
        el = ion.split("+")[0]
    elif "-" in ion:
        el = ion.split("-")[0]
    else:
        el = ion
    try:
        ox = int(float(row["OX. State"]))
        cn = int(float(str(row["Coord. #"]).strip().split()[0]))
        ir = float(row["Ionic Radius"])
    except Exception:
        continue
    rad.setdefault((el, ox), {}).setdefault(cn, []).append((ir, str(row["Spin State"]).strip()))

def lookup_r(el, ox, target_cn):
    d = rad.get((el, int(ox)), {})
    if not d:
        return None, None
    cns = sorted(d.keys())
    best_cn = min(cns, key=lambda c: (abs(c - target_cn), -c))
    vals = d[best_cn]
    # High-spin or mean if multiple
    hs = [v for v, s in vals if "HS" in s]
    r_val = hs[0] if hs else sum(v for v, _ in vals) / len(vals)
    return round(r_val, 2), best_cn

mismatches = 0
for i, r in ext.iterrows():
    rA_exp, cnA = lookup_r(r["A"], r["nA"], 12)
    rB_exp, cnB = lookup_r(r["B"], r["nB"], 6)
    rX_exp, cnX = lookup_r(r["X"], r["nX"], 6)
    cA, cB, cX = chi_map.get(r["A"]), chi_map.get(r["B"]), chi_map.get(r["X"])
    ok = (
        round(r["rA"], 2) == rA_exp and round(r["rB"], 2) == rB_exp and round(r["rX"], 2) == rX_exp
        and abs(r["chiA"] - cA) < 1e-6 and abs(r["chiB"] - cB) < 1e-6 and abs(r["chiX"] - cX) < 1e-6
        and r["rA"] > r["rB"]
        and (r["nA"] + r["nB"] + 3 * r["nX"] == 0)
        and r["split"] == "extension"
        and r["label"] in (1, -1)
    )
    if not ok:
        mismatches += 1
        print(f"MISMATCH row {i+2} {r['compound']}: "
              f"r=({r['rA']},{r['rB']},{r['rX']}) vs ({rA_exp}[CN{cnA}],{rB_exp}[CN{cnB}],{rX_exp}[CN{cnX}]), "
              f"chi=({r['chiA']},{r['chiB']},{r['chiX']}) vs ({cA},{cB},{cX})")
    else:
        print(f"OK {r['compound']:<8} label={r['label']:+d} ({int(r['nA'])},{int(r['nB'])},{int(r['nX'])}) "
              f"r=({rA_exp}[CN{cnA}],{rB_exp}[CN{cnB}],{rX_exp}[CN{cnX}])")

print(f"\nTotal rows: {len(ext)}, numeric/table mismatches: {mismatches}")
