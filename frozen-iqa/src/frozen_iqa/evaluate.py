"""Evaluation: SRCC / PLCC, paired bootstrap by group, and within-cell SRCC with the common-fit rule.

Resampling is by weights: draw d gives every row a weight (how many times its group was drawn), row 0 is all ones (the point estimate).
A weighted Spearman uses mid-ranks of the expanded resample, so a row drawn w times counts w times and ties share their run's mean rank.
A statistic that cannot be computed in a draw (a constant side, nothing left) is NaN, never 0: callers see "undefined".
"""
import itertools

import numpy as np
from scipy.stats import pearsonr, spearmanr


def srcc(pred, y):
    return float(spearmanr(pred, y)[0])


def plcc(pred, y):
    return float(pearsonr(pred, y)[0])


# ---------------------------------------------------------------- weights and weighted rank correlation

def group_weights(groups, n_boot=2000, seed=0):
    """[1 + n_boot, n] weights: row 0 is ones; each other row resamples whole groups with replacement (near-duplicates, references, components stay together)."""
    g = np.unique(np.asarray(groups), return_inverse=True)[1]
    n_groups = int(g.max()) + 1
    draws = np.random.default_rng(seed).integers(0, n_groups, (n_boot, n_groups))
    counts = np.stack([np.bincount(d, minlength=n_groups) for d in draws]).astype(float)
    return np.concatenate([np.ones((1, len(g))), counts[:, g]])


def _wrank(p, W):
    """Weighted mid-ranks of p [n] under each weight row W [D, n] -> [D, n]."""
    o = np.argsort(p, kind="stable")
    ps = p[o]
    start = np.concatenate([[0], np.flatnonzero(ps[1:] != ps[:-1]) + 1])               # first position of each run of equal values
    run = np.repeat(np.arange(len(start)), np.diff(np.concatenate([start, [len(ps)]])))
    Ws = W[:, o]
    before = np.concatenate([np.zeros((W.shape[0], 1)), np.cumsum(Ws, 1)], 1)[:, start]   # weight strictly below each run
    total = np.add.reduceat(Ws, start, axis=1)
    r = np.empty(W.shape)
    r[:, o] = (before + (total + 1) / 2)[:, run]
    return r


def _wcorr(ra, rb, W):
    sw = W.sum(1)
    da, db = ra - ((W * ra).sum(1) / sw)[:, None], rb - ((W * rb).sum(1) / sw)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W * da * db).sum(1) / np.sqrt((W * da * da).sum(1) * (W * db * db).sum(1))


def weighted_srcc(pred, y, W):
    """Spearman of pred [n] with y [n] under every weight row W [D, n] -> [D]."""
    return _wcorr(_wrank(np.asarray(pred, float), W), _wrank(np.asarray(y, float), W), W)


def summary(values):
    """Draws [1 + B] (row 0 = point) -> point, 95% percentile interval over the defined draws, and how many draws were undefined."""
    a = np.asarray(values, float)
    v = a[1:][np.isfinite(a[1:])]
    return {"point": float(a[0]), "ci95": [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [float("nan")] * 2,
            "n_undefined_draws": int((~np.isfinite(a[1:])).sum())}


def paired_bootstrap(pred_a, pred_b, y, groups, n_boot=2000, seed=0):
    """SRCC of two predictors on the same rows with the same group resamples -> {"a", "b", "a_minus_b"}, each a summary()."""
    W = group_weights(groups, n_boot, seed)
    ra, rb = weighted_srcc(pred_a, y, W), weighted_srcc(pred_b, y, W)
    return {"a": summary(ra), "b": summary(rb), "a_minus_b": summary(ra - rb)}


# ---------------------------------------------------------------- within-cell SRCC

def _wrank_small(X, W):
    """Weighted mid-ranks of a few items: X [G, m] (G cells, m items), W [D, m] -> [D, G, m]."""
    lt = (X[:, None, :] < X[:, :, None]).astype(float)         # [G, i, j]: x_j < x_i
    eq = (X[:, None, :] == X[:, :, None]).astype(float)
    return np.einsum("dj,gij->dgi", W, lt) + (np.einsum("dj,gij->dgi", W, eq) + 1) / 2


def within_cell_srcc(P, Y, W):
    """Per cell, the weighted Spearman across items, then the mean over the cells where it is defined.
    P, Y: [items, cells]; W: [D, items] -> [D] (NaN when no cell is defined, e.g. a constant predictor)."""
    X, Z = np.asarray(P, float).T, np.asarray(Y, float).T
    rx, ry, w = _wrank_small(X, W), _wrank_small(Z, W), W[:, None, :]
    sw = w.sum(2, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx, dy = rx - (w * rx).sum(2, keepdims=True) / sw, ry - (w * ry).sum(2, keepdims=True) / sw
        S = (w * dx * dy).sum(2) / np.sqrt((w * dx * dx).sum(2) * (w * dy * dy).sum(2))        # [D, cells]
    return mean_defined(S)


def mean_defined(S):
    """Mean over the last axis of the finite entries; NaN where none is finite."""
    ok = np.isfinite(S)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok.any(-1), np.where(ok, S, 0).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan)


def held_out_sets(items, k):
    """Every set of k items."""
    return [tuple(s) for s in itertools.combinations(sorted(set(items)), k)]


def common_fit_within_cell(preds, y, item, cell, held_sets, W):
    """The common-fit rule. Each held set S of items is predicted by ONE fit that never saw any of S (preds[i] is that fit's prediction
    for every row, only the rows of S are read). Within each cell the items of S are ranked against each other, so they share the fit and any
    per-cell offset; the cell scores are averaged over cells, then over held sets.
    y, item, cell: [n] per row, exactly one row per (item, cell). W: [D, n_items] item weights in sorted item order
    (group_weights over the sorted unique items). -> [D]."""
    item, cell, y = np.asarray(item), np.asarray(cell), np.asarray(y, float)
    names, cells = np.unique(item), np.unique(cell)
    grid = np.full((len(names), len(cells)), -1)
    ni, ci = np.searchsorted(names, item), np.searchsorted(cells, cell)
    if len(set(zip(ni.tolist(), ci.tolist()))) != len(item) or len(item) != grid.size:
        raise ValueError("need exactly one row per (item, cell)")
    grid[ni, ci] = np.arange(len(item))
    per_set = []
    for S, p in zip(held_sets, preds):
        rows = np.searchsorted(names, list(S))
        Pg, Yg = np.asarray(p, float)[grid[rows]], y[grid[rows]]
        if not np.isfinite(Pg).all():
            raise ValueError(f"held set {S} has rows without a prediction")
        per_set.append(within_cell_srcc(Pg, Yg, W[:, rows]))
    return mean_defined(np.stack(per_set).T)


def paired_gap(cells_a, cells_b):
    """A minus B on common cells only. cells_a, cells_b: per fold, [D, cells] within-cell scores (NaN = undefined).
    A cell undefined for either side is dropped from both averages (otherwise the two means would cover different cells).
    -> (A [D], B [D], A - B [D]), each averaged over cells, then over the folds defined in a draw."""
    a_f, b_f = [], []
    for a, b in zip(cells_a, cells_b):
        ok = np.isfinite(a) & np.isfinite(b)
        a_f.append(mean_defined(np.where(ok, a, np.nan)))
        b_f.append(mean_defined(np.where(ok, b, np.nan)))
    A, B = mean_defined(np.stack(a_f).T), mean_defined(np.stack(b_f).T)
    return A, B, A - B
