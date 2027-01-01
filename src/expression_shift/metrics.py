"""Scores: per-gene correlation, variance split, recovered variance and bootstrap."""

from __future__ import annotations

import numpy as np

CONSTANT = 1e-20


def _centred(values, mask):
    weights = mask.astype(float)
    count = weights.sum(axis=0)
    mean = (values * weights).sum(axis=0) / np.maximum(count, 1)
    return (values - mean) * weights, count


def _spreads(y, pred, mask, min_n):
    """Centred columns, their sums of squares and which columns can be scored."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.ones(y.shape, dtype=bool) if mask is None else mask
    dy, count = _centred(y, mask)
    dp, _ = _centred(pred, mask)
    var_y = (dy**2).sum(axis=0)
    var_p = (dp**2).sum(axis=0)
    return dy, dp, var_y, var_p, (count >= min_n) & (var_y > 0)


def pearson_by_gene(y, pred, mask=None, min_n: int = 10) -> np.ndarray:
    """Pearson r per column; a constant prediction scores 0, unscorable y gives nan."""
    dy, dp, var_y, var_p, scorable = _spreads(y, pred, mask, min_n)
    varying = scorable & (var_p > CONSTANT)
    r = np.full(dy.shape[1], np.nan)
    r[scorable] = 0.0
    r[varying] = (dy * dp).sum(axis=0)[varying] / np.sqrt(var_y * var_p)[varying]
    return r


def constant_prediction_by_gene(y, pred, mask=None, min_n: int = 10) -> np.ndarray:
    """True for the columns that can be scored and whose prediction never varies."""
    _, _, _, var_p, scorable = _spreads(y, pred, mask, min_n)
    return scorable & (var_p <= CONSTANT)


def within_r2_by_gene(y, pred, mask=None, min_n: int = 10) -> np.ndarray:
    """Per-gene R2 after centring observations and predictions on their own means."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.ones(y.shape, dtype=bool) if mask is None else mask
    dy, count = _centred(y, mask)
    dp, _ = _centred(pred, mask)
    var_y = (dy**2).sum(axis=0)
    ok = (count >= min_n) & (var_y > 0)
    r2 = np.full(y.shape[1], np.nan)
    r2[ok] = 1 - ((dy - dp) ** 2).sum(axis=0)[ok] / var_y[ok]
    return r2


def variance_split(y) -> dict[str, float]:
    """Sum of squares of (individuals, genes) values split between and within genes."""
    y = np.asarray(y, dtype=float)
    gene_means = y.mean(axis=0)
    between = y.shape[0] * ((gene_means - y.mean()) ** 2).sum()
    within = ((y - gene_means) ** 2).sum()
    return {
        "between": float(between),
        "within": float(within),
        "between_share": float(between / (between + within)),
    }


def recovered_variance(y, pred) -> dict[str, float]:
    """R2 on the between-gene and within-gene parts, and the across-gene correlation."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    n = y.shape[0]
    if n == 0:
        return {"r2_between": np.nan, "r2_within": np.nan, "across_gene_r": np.nan}
    y_mean, p_mean = y.mean(axis=0), pred.mean(axis=0)
    ss_between = n * ((y_mean - y.mean()) ** 2).sum()
    sse_between = n * ((y_mean - p_mean) ** 2).sum()
    obs, fit = y - y_mean, pred - p_mean
    ss_within = (obs**2).sum()
    sse_within = ((obs - fit) ** 2).sum()
    across = np.corrcoef(y_mean, p_mean)[0, 1]
    return {
        "r2_between": float(1 - sse_between / ss_between),
        "r2_within": float(1 - sse_within / ss_within),
        "across_gene_r": float(across),
    }


def bootstrap_mean(values, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Mean of the non-nan values and a percentile interval from resampling them."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(1)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(values.mean()), float(low), float(high)


def bootstrap_mean_difference(a, b, n_boot: int = 2000, seed: int = 0):
    """Mean paired difference over genes with a percentile interval."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_mean(diff, n_boot=n_boot, seed=seed)
