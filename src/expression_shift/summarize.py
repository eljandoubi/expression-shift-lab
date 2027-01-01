"""Turn pooled held-out predictions into the scores reported in the tables."""

from __future__ import annotations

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


def r2_against_mean(y, pred, mean_pred) -> np.ndarray:
    """Per-gene 1 - SSE(model) / SSE(gene-mean model) over the same rows."""
    sse = ((y - pred) ** 2).sum(axis=0)
    baseline = ((y - mean_pred) ** 2).sum(axis=0)
    return 1 - sse / baseline


def model_scores(
    y, preds, rows=None, mean_preds=None, threshold=THRESHOLD, n_boot: int = 2000
):
    """Scores of one model over seeds; returns (summary dict, per-gene arrays)."""
    rows = np.ones(len(y), dtype=bool) if rows is None else rows
    seeds = sorted(preds)
    obs = y[rows]
    per_seed = [
        {
            "r": metrics.pearson_by_gene(obs, preds[s][rows]),
            "constant": metrics.constant_prediction_by_gene(obs, preds[s][rows]),
            "within": metrics.within_r2_by_gene(obs, preds[s][rows]),
            **metrics.recovered_variance(obs, preds[s][rows]),
        }
        for s in seeds
    ]
    r_gene = _mean_over_seeds([p["r"] for p in per_seed])
    mean_r, low, high = metrics.bootstrap_mean(r_gene, n_boot)
    seed_means = [float(np.nanmean(p["r"])) for p in per_seed]
    within_gene = _mean_over_seeds([p["within"] for p in per_seed])
    within_mean = metrics.bootstrap_mean(within_gene, n_boot)
    summary = {
        "n_genes": int(obs.shape[1]),
        "n_genes_scored": int((~np.isnan(r_gene)).sum()),
        "n_constant_by_seed": [int(p["constant"].sum()) for p in per_seed],
        "n_individuals": int(rows.sum()),
        "seeds": seeds,
        "mean_r": mean_r,
        "mean_r_ci": [low, high],
        "mean_r_by_seed": seed_means,
        "mean_r_seed_sd": _spread(seed_means),
        "genes_at_least_threshold_by_seed": [
            int(np.nansum(p["r"] >= threshold)) for p in per_seed
        ],
        "threshold": threshold,
        "r2_between_by_seed": [p["r2_between"] for p in per_seed],
        "r2_within_by_seed": [p["r2_within"] for p in per_seed],
        "across_gene_r_by_seed": [p["across_gene_r"] for p in per_seed],
        "mean_gene_r2_within": within_mean[0],
        "mean_gene_r2_within_ci": list(within_mean[1:]),
    }
    arrays = {"r": r_gene, "within_r2": within_gene}
    if mean_preds is not None:
        oos = _mean_over_seeds(
            [r2_against_mean(obs, preds[s][rows], mean_preds[s][rows]) for s in seeds]
        )
        value, low, high = metrics.bootstrap_mean(oos, n_boot)
        summary["r2_vs_gene_mean"] = value
        summary["r2_vs_gene_mean_ci"] = [low, high]
        summary["share_genes_better_than_mean"] = float(np.nanmean(oos > 0))
        arrays["r2_vs_gene_mean"] = oos
    return summary, arrays


def null_quantiles(r_gene) -> dict[str, float]:
    """Spread of per-gene correlations when genotype rows are permuted."""
    values = np.asarray(r_gene)
    values = values[~np.isnan(values)]
    return {
        "sd": float(values.std()),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
    }
