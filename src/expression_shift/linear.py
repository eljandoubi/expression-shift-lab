"""Per-gene models on cis dosages: gene mean, ridge in dual form and elastic net."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV

MIN_MAF = 0.05
RIDGE_RATIOS = 10.0 ** np.arange(-2.0, 3.01, 0.5)
L1_RATIO = 0.5
N_ALPHAS = 12
ALPHA_EPS = 0.05


@dataclass
class Fit:
    """Test predictions, inner-CV R2 at the chosen penalty and model size."""

    pred: np.ndarray
    cv_r2: float
    size: int


def standardise(x_train, x_test, min_maf: float = MIN_MAF):
    """Drop rare or constant SNPs of x_train and scale both blocks with its moments."""
    freq = x_train.mean(axis=0) / 2
    spread = x_train.std(axis=0)
    keep = (np.minimum(freq, 1 - freq) >= min_maf) & (spread > 0)
    train, test = x_train[:, keep], x_test[:, keep]
    mean = train.mean(axis=0)
    return (train - mean) / spread[keep], (test - mean) / spread[keep]


def mean_fit(y_train, n_test: int) -> Fit:
    """Predict the training mean for every test individual."""
    return Fit(np.full(n_test, np.mean(y_train)), 0.0, 0)


def _baseline_sse(y, folds) -> float:
    return sum(((y[val] - y[train].mean()) ** 2).sum() for train, val in folds)


def _dual_predict(k_train, k_cross, y_train, penalties):
    """Ridge predictions, one column per penalty, from the kernels X X' and X_new X'."""
    ybar = y_train.mean()
    col = k_train.mean(axis=0)
    centred = k_train - col[None, :] - col[:, None] + col.mean()
    cross = k_cross - k_cross.mean(axis=1)[:, None] - col[None, :] + col.mean()
    values, vectors = np.linalg.eigh(centred)
    values = np.clip(values, 0.0, None)
    weights = (vectors.T @ (y_train - ybar))[:, None]
    coef = weights / (values[:, None] + penalties[None, :])
    return ybar + (cross @ vectors) @ coef


def ridge_fit(x_train, y_train, x_test, folds, ratios=RIDGE_RATIOS) -> Fit:
    """Ridge with its penalty chosen by inner CV on the training rows."""
    p = x_train.shape[1]
    if p == 0:
        return mean_fit(y_train, len(x_test))
    y_train = np.asarray(y_train, dtype=np.float64)
    penalties = ratios * p
    kernel = (x_train @ x_train.T).astype(np.float64)
    sse = np.zeros(len(penalties))
    for train, val in folds:
        pred = _dual_predict(
            kernel[np.ix_(train, train)],
            kernel[np.ix_(val, train)],
            y_train[train],
            penalties,
        )
        sse += ((y_train[val][:, None] - pred) ** 2).sum(axis=0)
    best = int(np.argmin(sse))
    cv_r2 = 1 - sse[best] / _baseline_sse(y_train, folds)
    cross = (x_test @ x_train.T).astype(np.float64)
    pred = _dual_predict(kernel, cross, y_train, penalties[best : best + 1])[:, 0]
    return Fit(pred, float(cv_r2), p)


def enet_fit(x_train, y_train, x_test, folds, l1_ratio: float = L1_RATIO) -> Fit:
    """Elastic net with its penalty chosen by inner CV on the training rows."""
    if x_train.shape[1] == 0 or np.ptp(y_train) == 0:
        return mean_fit(y_train, len(x_test))
    model = ElasticNetCV(
        l1_ratio=l1_ratio,
        alphas=N_ALPHAS,
        eps=ALPHA_EPS,
        cv=folds,
        precompute=False,
        max_iter=1000,
        tol=1e-3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x_train, y_train)
    n_val = np.array([len(val) for _, val in folds])
    mse = model.mse_path_[0] if model.mse_path_.ndim == 3 else model.mse_path_
    sse = (mse * n_val).sum(axis=1)
    cv_r2 = 1 - sse.min() / _baseline_sse(np.asarray(y_train), folds)
    return Fit(model.predict(x_test), float(cv_r2), int(np.count_nonzero(model.coef_)))
