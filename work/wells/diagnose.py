"""Diagnostic analysis of abx3.csv, Goldschmidt t, and Bartel tau."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import score

cols = score.load()
df = pd.read_csv(ROOT / "data" / "abx3.csv")

tau_model = score.TrackA("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")
t_model = score.TrackA("(rA + rX)/(sqrt(2)*(rB + rX))")

tau_vals = score.evaluate(tau_model.tree, cols)
t_vals = score.evaluate(t_model.tree, cols)

df["tau"] = tau_vals
df["t"] = t_vals
df["rA_rB"] = df["rA"] / df["rB"]
df["rX_rB"] = df["rX"] / df["rB"]
df["rB_rX"] = df["rB"] / df["rX"]
df["charge_fam"] = df["nA"].astype(int).astype(str) + "-" + df["nB"].astype(int).astype(str) + "-" + df["nX"].astype(int).abs().astype(str)

tau_state = tau_model.fit(cols)
tau_pred = tau_model.predict(tau_state, cols)
t_state = t_model.fit(cols)
t_pred = t_model.predict(t_state, cols)

df["tau_pred"] = tau_pred
df["tau_ok"] = tau_pred == df["label"]
df["t_pred"] = t_pred
df["t_ok"] = t_pred == df["label"]

print(f"Total compounds: {len(df)}, perovskites: {(df.label==1).sum()}, non-perovskites: {(df.label==-1).sum()}")
print(f"tau full threshold: {tau_state}, acc: {df.tau_ok.mean():.4f}, errors: {(~df.tau_ok).sum()}, non-finite: {np.isnan(tau_vals).sum()}")
print(f"t   full threshold: {t_state}, acc: {df.t_ok.mean():.4f}, errors: {(~df.t_ok).sum()}")

print("\n--- Non-finite tau compounds ---")
print(df[df["tau"].isna()][["compound", "label", "X", "nA", "nB", "rA", "rB", "rX", "rA_rB"]].to_string(index=False))

print("\n--- rA <= rB compounds ---")
print(df[df["rA"] <= df["rB"]][["compound", "label", "X", "nA", "nB", "rA", "rB", "rX", "tau"]].to_string(index=False))

print("\n--- Breakdown by Anion X ---")
for x, g in df.groupby("X"):
    n = len(g)
    pos = (g.label == 1).sum()
    neg = (g.label == -1).sum()
    tau_err = (~g.tau_ok).sum()
    fp = ((g.tau_pred == 1) & (g.label == -1)).sum()
    fn = ((g.tau_pred == -1) & (g.label == 1)).sum()
    print(f"  {x:<3} n={n:<3} (+{pos:<3}/-{neg:<3})  tau_acc={g.tau_ok.mean():.4f} (err={tau_err:<2}, FP={fp:<2}, FN={fn:<2})  t_acc={g.t_ok.mean():.4f}")

print("\n--- Breakdown by Charge Family ---")
for cf, g in df.groupby("charge_fam"):
    n = len(g)
    pos = (g.label == 1).sum()
    neg = (g.label == -1).sum()
    tau_err = (~g.tau_ok).sum()
    fp = ((g.tau_pred == 1) & (g.label == -1)).sum()
    fn = ((g.tau_pred == -1) & (g.label == 1)).sum()
    print(f"  {cf:<7} n={n:<3} (+{pos:<3}/-{neg:<3})  tau_acc={g.tau_ok.mean():.4f} (err={tau_err:<2}, FP={fp:<2}, FN={fn:<2})  t_acc={g.t_ok.mean():.4f}")

print("\n--- LOAO thresholds and per-anion errors for tau ---")
everyone = np.arange(cols["n"])
for anion in score.ANIONS:
    tr = everyone[cols["X"] != anion]
    te = everyone[cols["X"] == anion]
    st = tau_model.fit(score.take(cols, tr))
    p = tau_model.predict(st, score.take(cols, te))
    y = cols["label"][te]
    ba = score.balanced_accuracy(p, y)
    acc = score.accuracy(p, y)
    fp = int(((p == 1) & (y == -1)).sum())
    fn = int(((p == -1) & (y == 1)).sum())
    print(f"  holdout {anion:<3}: thr={st[0]:.5f} ({st[1]})  bal_acc={ba:.4f}  plain={acc:.4f}  FP={fp} FN={fn}")

print("\n--- All Iodide compounds sorted by tau ---")
iod = df[df["X"] == "I"].sort_values("tau")
print(iod[["compound", "label", "split", "nA", "nB", "rA", "rB", "rX", "rA_rB", "rX_rB", "tau", "t"]].to_string(index=False))

print("\n--- All tau errors on full fit (48 compounds) ---")
errs = df[~df["tau_ok"]].copy()
errs["err_type"] = np.where(errs["label"] == 1, "FN", "FP")
errs["margin"] = errs["tau"] - tau_state[0]
print(errs.sort_values(["X", "err_type", "tau"])[["compound", "X", "charge_fam", "err_type", "rA", "rB", "rX", "rA_rB", "rX_rB", "tau", "margin", "t"]].to_string(index=False))
