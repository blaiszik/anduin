"""Reference bar: a flexible ceiling. Random forest (300 trees, fixed seed, one thread) on the
nine numeric columns plus t, rA/rB and rB/rX. Anion identity is available only through the
numbers (radii, charge, electronegativity), not by name. Not a tolerance factor."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

COLS = ["rA", "rB", "rX", "nA", "nB", "nX", "chiA", "chiB", "chiX"]


def feats(r):
    base = [r[c] for c in COLS]
    t = (r["rA"] + r["rX"]) / (np.sqrt(2) * (r["rB"] + r["rX"]))
    return np.column_stack(base + [t, r["rA"] / r["rB"], r["rB"] / r["rX"]])


def fit(train):
    return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1).fit(feats(train), train["label"])


def predict(state, rows):
    return state.predict(feats(rows))
