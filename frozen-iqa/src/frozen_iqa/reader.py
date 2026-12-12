"""The reader: closed-form kernel ridge on the block features.

One Gaussian kernel per block, each scaled to unit mean diagonal, then averaged with equal weight.
Rows are standardised on the fit rows. Each block's width is `mult` x the median pairwise distance of the fit rows,
with one `mult` shared by all blocks. The multiplier and the ridge penalty come from an inner cross-validation
on the training rows only: least squared error, ties to the larger penalty, then the narrower width.
"""
import json
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import config
from .features import atomic_savez


class _Block:
    """One block's fit rows, standardised on themselves, with their squared distances and median width."""

    def __init__(self, X):
        X = np.asarray(X, np.float64)
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.A = (X - self.mu) / self.sd
        self.sa = (self.A ** 2).sum(1)
        self.D2 = np.maximum(self.sa[:, None] + self.sa[None, :] - 2 * self.A @ self.A.T, 0)
        n = len(X)
        distances = self.D2[~np.eye(n, dtype=bool)]
        np.sqrt(distances, out=distances)
        self.w0 = float(max(np.median(distances, overwrite_input=True), 1e-6))

    def cross_d2(self, Xte):
        """Squared distances from new rows to the fit rows: [m, n]."""
        B = (np.asarray(Xte, np.float64) - self.mu) / self.sd
        return np.maximum((B ** 2).sum(1)[:, None] + self.sa[None, :] - 2 * B @ self.A.T, 0)


def _gram(blocks, mult):
    """Fit-row kernel summed over blocks -> (K [n, n], per-block unit-diagonal scales)."""
    K, scales = None, []
    for b in blocks:
        Kg = np.exp(-b.D2 / (2 * (mult * b.w0) ** 2))
        sc = 1.0 / float(np.mean(np.diag(Kg)))
        scales.append(sc)
        K = Kg * sc if K is None else K + Kg * sc
    if len(blocks) > 1:
        K /= len(blocks)
    return K, scales


def _cross(blocks, d2s, mult, scales):
    """Kernel between new rows and fit rows [m, n], same arithmetic as _gram."""
    Kt = None
    for b, d2, sc in zip(blocks, d2s, scales):
        k = np.exp(-d2 / (2 * (mult * b.w0) ** 2)) * sc
        Kt = k if Kt is None else Kt + k
    return Kt / len(blocks) if len(blocks) > 1 else Kt


def solve_paths(K, rhs, penalties):
    """Solve (K + lam I) a = rhs for every penalty -> {lam: a}. K is overwritten.
    Up to SHARE_MAX rows one eigendecomposition serves all penalties; above it, one Cholesky per penalty (ascending, on the same matrix)."""
    out = {}
    if K.shape[0] <= config.SHARE_MAX:
        sv, V = np.linalg.eigh(K)
        b = V.T @ rhs
        for lam in penalties:
            out[lam] = V @ (b / (np.maximum(sv, 0) + lam))
        return out
    done = 0.0
    for lam in sorted(penalties):
        K.flat[::K.shape[0] + 1] += lam - done
        done = lam
        out[lam] = cho_solve(cho_factor(K, lower=True, check_finite=False), rhs, check_finite=False)
    return out


def make_folds(n, seed=config.SEED, k=config.INNER_FOLDS, groups=None):
    """Inner-CV fold of every row. Random rows by default; with `groups`, whole groups (e.g. reference images) go to one fold."""
    rng = np.random.default_rng(seed)
    if groups is None:
        return rng.permutation(n) % k
    pos = {g: i % k for i, g in enumerate(rng.permutation(np.unique(groups)))}
    return np.array([pos[g] for g in groups])


def select(X, y, folds, mults=config.MULTS, penalties=config.PENALTIES):
    """Inner cross-validation over (mult, penalty). -> (best (mult, penalty), {(mult, penalty): summed squared error})."""
    X, y = _fit_arrays(X, y)
    folds = np.asarray(folds)
    if folds.shape != y.shape or not np.issubdtype(folds.dtype, np.integer):
        raise ValueError("inner CV needs one integer fold assignment per row")
    labels, sizes = np.unique(folds, return_counts=True)
    if len(labels) < 2 or len(y) - sizes.max() < 2:
        raise ValueError("inner CV needs at least two folds and two training rows in every fold")
    err = {}
    for f in labels:
        tr, va = folds != f, folds == f
        blocks = [_Block(X[tr, b]) for b in range(X.shape[1])]
        d2va = [bl.cross_d2(X[va, b]) for b, bl in enumerate(blocks)]
        ym = y[tr].mean()
        for m in mults:
            K, scales = _gram(blocks, m)
            Kva = _cross(blocks, d2va, m, scales)
            for lam, a in solve_paths(K, y[tr] - ym, penalties).items():
                err[(m, lam)] = err.get((m, lam), 0.0) + float(((Kva @ a + ym - y[va]) ** 2).sum())
    if not err or not np.isfinite(list(err.values())).all():
        raise ValueError("inner CV did not produce finite grid errors")
    return min(err, key=lambda k: (err[k], -k[1], k[0])), err


class Reader:
    """A fitted reader: the fit rows' features, dual coefficients and the chosen setting. Everything needed to score is stored."""

    def __init__(self, X, alpha, ym, mult, lam, w0, scales, info=None):
        self.X, self.alpha, self.ym, self.mult, self.lam = X, alpha, float(ym), float(mult), float(lam)
        self.w0, self.scales, self.info = list(w0), list(scales), info or {}
        self._blocks = None

    def _prepare(self):
        """Standardised fit rows per block (recomputed from X, so they are never stored twice)."""
        if self._blocks is None:
            self._blocks = []
            for b in range(self.X.shape[1]):
                blk = _Block.__new__(_Block)
                Xb = np.asarray(self.X[:, b], np.float64)
                blk.mu, sd = Xb.mean(0), Xb.std(0)
                blk.sd = np.where(sd > 0, sd, 1.0)
                blk.A = (Xb - blk.mu) / blk.sd
                blk.sa = (blk.A ** 2).sum(1)
                blk.w0 = self.w0[b]
                self._blocks.append(blk)
        return self._blocks

    def predict(self, X, batch=2048):
        """Scores for feature rows X [m, B, D]."""
        X = np.asarray(X)
        if X.ndim != 3 or X.shape[1:] != self.X.shape[1:] or not np.isfinite(X).all():
            raise ValueError("prediction needs finite features with the fitted block dimensions")
        blocks = self._prepare()
        out = np.empty(len(X))
        for i in range(0, len(X), batch):
            d2 = [bl.cross_d2(X[i:i + batch, b]) for b, bl in enumerate(blocks)]
            out[i:i + batch] = _cross(blocks, d2, self.mult, self.scales) @ self.alpha + self.ym
        return out

    def save(self, path):
        meta = config.as_dict()
        for field in ("model_id", "revision", "blocks", "max_patches"):
            del meta[field]
        meta.update(self.info.get("feature_signature", {}))
        atomic_savez(path, X=self.X, alpha=self.alpha, ym=self.ym, mult=self.mult, lam=self.lam, w0=np.array(self.w0), scales=np.array(self.scales),
                     meta=np.array(json.dumps({**meta, "info": self.info})))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            return cls(z["X"], z["alpha"], z["ym"], z["mult"], z["lam"], z["w0"], z["scales"], meta.get("info"))


def _fit_arrays(X, y):
    X, y = np.asarray(X, np.float32), np.asarray(y, float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if X.ndim != 3 or min(X.shape[1:]) < 1 or len(X) < 2 or y.shape != (len(X),):
        raise ValueError("fit needs at least two feature rows [n, blocks, dimensions] and one scalar target per row")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("fit needs finite features and targets")
    return X, y


def fit_reader(X, y, groups=None, setting=None, seed=config.SEED, mults=config.MULTS, penalties=config.PENALTIES, folds=config.INNER_FOLDS):
    """Fit on features X [n, B, D] and scores y [n].
    The (mult, penalty) comes from inner CV unless `setting` is given. `groups` keeps each group inside one inner fold."""
    X, y = _fit_arrays(X, y)
    if groups is not None and np.shape(groups) != y.shape:
        raise ValueError("fit needs one group per row")
    info = {"n": len(y), "folds": 0}
    t0 = time.perf_counter()
    if setting is None:
        if folds < 2:
            raise ValueError("inner CV needs at least two folds")
        assignments = make_folds(len(y), seed, folds, groups)
        setting, err = select(X, y, assignments, mults, penalties)
        info["folds"] = len(np.unique(assignments))
        info["cv_seconds"] = time.perf_counter() - t0
        info["cv_rmse"] = {f"{m},{l}": float(np.sqrt(e / len(y))) for (m, l), e in err.items()}
    mult, lam = setting
    if not np.isfinite([mult, lam]).all() or min(mult, lam) <= 0:
        raise ValueError("width multiplier and ridge penalty must be finite and positive")
    t1 = time.perf_counter()
    blocks = [_Block(X[:, b]) for b in range(X.shape[1])]
    K, scales = _gram(blocks, mult)
    ym = y.mean()
    alpha = solve_paths(K, y - ym, [lam])[lam]
    if not np.isfinite(alpha).all():
        raise ValueError("fit did not produce finite coefficients")
    info.update(final_fit_seconds=time.perf_counter() - t1, mult=float(mult), penalty=float(lam))
    return Reader(X, alpha, ym, mult, lam, [b.w0 for b in blocks], scales, info)
