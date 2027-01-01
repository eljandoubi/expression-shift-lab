"""Turn pooled held-out predictions into the scores reported in the tables."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np

from expression_shift import metrics

THRESHOLD = 0.2


def _mean_over_seeds(arrays):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(arrays), axis=0)


def _spread(values) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _mean_of_defined(values) -> float:
    """Mean of the non-nan values, nan when there is none."""
    values = np.asarray(values, dtype=float)
    return np.nan if np.isnan(values).all() else float(np.nanmean(values))


def _finite_or_none(value):
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def to_json(content) -> str:
    """Strict JSON text in which NaN and infinity are written as null."""
    return json.dumps(_finite_or_none(content), indent=2, allow_nan=False) + "\n"


def r2_against_mean(y, pred, mean_pred) -> np.ndarray:
    """Per-gene 1 - SSE(model) / SSE(gene-mean model) over the same rows."""
    sse = ((y - pred) ** 2).sum(axis=0)
    baseline = ((y - mean_pred) ** 2).sum(axis=0)
    r2 = np.full(baseline.shape, np.nan)
    defined = baseline > 0
    r2[defined] = 1 - sse[defined] / baseline[defined]
    return r2


def _group_mean(values):
    """Mean over groups of rows; a single group keeps its value as it is."""
    if len(values) == 1:
        return values[0]
    return _mean_over_seeds(values)


def _seed_scores(y, pred, mean_pred, groups, threshold) -> dict:
    """Scores of one seed: each group of rows on its own, then the mean over groups."""
    parts = []
    for rows in groups:
        obs, fit = y[rows], pred[rows]
        r = metrics.pearson_by_gene(obs, fit)
        part = {
            "r": r,
            "at_threshold": int(np.nansum(r >= threshold)),
            "constant": int(metrics.constant_prediction_by_gene(obs, fit).sum()),
            "within": metrics.within_r2_by_gene(obs, fit),
            **metrics.recovered_variance(obs, fit),
        }
        if mean_pred is not None:
            part["r2_vs_mean"] = r2_against_mean(obs, fit, mean_pred[rows])
        parts.append(part)
    return {key: _group_mean([p[key] for p in parts]) for key in parts[0]}


def model_scores(
    y,
    preds,
    rows=None,
    mean_preds=None,
    threshold=THRESHOLD,
    n_boot: int = 2000,
    groups=None,
):
    """Scores of one model over seeds; groups are scored one by one, never pooled."""
    seeds = sorted(preds)
    grouped = groups is not None
    if not grouped:
        rows = np.ones(len(y), dtype=bool) if rows is None else rows
        groups = {s: [np.flatnonzero(rows)] for s in seeds}
    per_seed = [
        _seed_scores(
            y,
            preds[s],
            None if mean_preds is None else mean_preds[s],
            groups[s],
            threshold,
        )
        for s in seeds
    ]
    r_gene = _mean_over_seeds([p["r"] for p in per_seed])
    mean_r, low, high = metrics.bootstrap_mean(r_gene, n_boot)
    seed_means = [_mean_of_defined(p["r"]) for p in per_seed]
    within_gene = _mean_over_seeds([p["within"] for p in per_seed])
    within_mean = metrics.bootstrap_mean(within_gene, n_boot)
    sizes = [len(rows) for rows in groups[seeds[0]]]
    summary = {
        "n_genes": int(y.shape[1]),
        "n_genes_scored": int((~np.isnan(r_gene)).sum()),
        "n_constant_by_seed": [p["constant"] for p in per_seed],
        "n_individuals": sum(sizes),
        "seeds": seeds,
        "mean_r": mean_r,
        "mean_r_ci": [low, high],
        "mean_r_by_seed": seed_means,
        "mean_r_seed_sd": _spread(seed_means),
        "genes_at_least_threshold_by_seed": [p["at_threshold"] for p in per_seed],
        "threshold": threshold,
        "r2_between_by_seed": [p["r2_between"] for p in per_seed],
        "r2_within_by_seed": [p["r2_within"] for p in per_seed],
        "across_gene_r_by_seed": [p["across_gene_r"] for p in per_seed],
        "mean_gene_r2_within": within_mean[0],
        "mean_gene_r2_within_ci": list(within_mean[1:]),
    }
    if grouped:
        summary["group_sizes"] = sizes
    arrays = {"r": r_gene, "within_r2": within_gene}
    if mean_preds is not None:
        oos = _mean_over_seeds([p["r2_vs_mean"] for p in per_seed])
        value, low, high = metrics.bootstrap_mean(oos, n_boot)
        summary["r2_vs_gene_mean"] = value
        summary["r2_vs_gene_mean_ci"] = [low, high]
        defined = ~np.isnan(oos)
        better = (oos[defined] > 0).mean() if defined.any() else np.nan
        summary["share_genes_better_than_mean"] = float(better)
        arrays["r2_vs_gene_mean"] = oos
    return summary, arrays


def null_quantiles(r_gene) -> dict[str, float]:
    """Spread of per-gene correlations when genotype rows are permuted."""
    values = np.asarray(r_gene)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return {"sd": np.nan, "p95": np.nan, "p99": np.nan}
    return {
        "sd": float(values.std()),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
    }
