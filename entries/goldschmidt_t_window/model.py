"""Goldschmidt's t with a two-sided window: perovskite when lo < t < hi.

The worked example of a Track B entry. The scorer calls fit() on the training rows and
predict() on rows whose labels it keeps to itself. `rows` is a dict of numpy arrays, one per
column of data/abx3.csv, plus rows["n"].
"""
import numpy as np


def t(rows):
    return (rows["rA"] + rows["rX"]) / (np.sqrt(2) * (rows["rB"] + rows["rX"]))


def fit(train):
    """Pick the window with the best training accuracy; ties go to the first found."""
    value, label = t(train), train["label"]
    cuts = np.unique(value)
    cuts = np.concatenate([[cuts[0] - 1], (cuts[:-1] + cuts[1:]) / 2, [cuts[-1] + 1]])
    order = np.argsort(value)
    gain = np.concatenate([[0], np.cumsum(label[order])])        # perovskites minus nonperovskites below each cut
    at = gain[np.searchsorted(value[order], cuts)]
    best, window = -np.inf, (cuts[0], cuts[-1])
    low_at, low_cut = np.inf, cuts[0]
    for cut, g in zip(cuts, at):                                 # best window ending at `cut` starts at the lowest gain so far
        if g < low_at:
            low_at, low_cut = g, cut
        if g - low_at > best:
            best, window = g - low_at, (low_cut, cut)
    return window


def predict(state, rows):
    lo, hi = state
    value = t(rows)
    return np.where((value > lo) & (value < hi), 1, -1)
