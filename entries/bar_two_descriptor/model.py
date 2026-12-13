"""Reference bar: the best axis-aligned rule on two descriptors, Goldschmidt's t and the
octahedral factor mu = rB/rX. A depth-3 decision tree on just those two numbers (no charges,
no anion identity), depth chosen by 5-fold inner CV inside fit(). Not a tolerance factor."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier


def feats(r):
    t = (r["rA"] + r["rX"]) / (np.sqrt(2) * (r["rB"] + r["rX"]))
    return np.column_stack([t, r["rB"] / r["rX"]])


def fit(train):
    X, y = feats(train), train["label"]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    best = max(range(1, 7), key=lambda d: (cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), X, y, cv=cv).mean(), -d))
    return DecisionTreeClassifier(max_depth=best, random_state=0).fit(X, y)


def predict(state, rows):
    return state.predict(feats(rows))
