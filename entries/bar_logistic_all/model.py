"""Reference bar: a simple fitted model on all the inputs. Standardized logistic regression
on the nine numeric columns plus t, rA/rB and rB/rX; regularization C chosen by inner CV in
fit(). Not a tolerance factor."""
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLS = ["rA", "rB", "rX", "nA", "nB", "nX", "chiA", "chiB", "chiX"]


def feats(r):
    base = [r[c] for c in COLS]
    t = (r["rA"] + r["rX"]) / (np.sqrt(2) * (r["rB"] + r["rX"]))
    return np.column_stack(base + [t, r["rA"] / r["rB"], r["rB"] / r["rX"]])


def fit(train):
    m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.01,0.03,0.1,0.3,1,3,10,30,100,300,1000], cv=5, max_iter=5000, scoring="accuracy"))
    return m.fit(feats(train), train["label"])


def predict(state, rows):
    return state.predict(feats(rows))
