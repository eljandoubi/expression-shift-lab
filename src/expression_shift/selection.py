"""Pick genes per fold on training rows; a gene must be picked in min_folds folds."""

from __future__ import annotations

import numpy as np

from expression_shift.pipeline import RunResult


def threshold_from_null(null_values, level: float = 0.95) -> float:
    """Quantile of the inner-CV R2 values pooled over genes, folds and shuffles."""
    pooled = np.concatenate([np.ravel(v) for v in null_values])
    return float(np.quantile(pooled, level))


def selection_masks(
    result: RunResult,
    model: str,
    threshold: float,
    n_individuals: int,
    min_folds: int = 3,
    test: str = "heldout",
):
    """Per seed, held-out cells of genes chosen on training data in min_folds folds."""
    n_genes = len(result.genes)
    masks, kept = {}, {}
    for seed in sorted({job.seed for job in result.jobs}):
        chosen = [
            (job.tests[test], result.cv_r2[(model, j)] > threshold)
            for j, job in enumerate(result.jobs)
            if job.seed == seed
        ]
        keep = sum(flags.astype(int) for _, flags in chosen) >= min_folds
        mask = np.zeros((n_individuals, n_genes), dtype=bool)
        for rows, flags in chosen:
            mask[np.ix_(rows, np.flatnonzero(flags & keep))] = True
        masks[seed], kept[seed] = mask, keep
    return masks, kept


def leave_one_seed_out(null_by_seed: dict[int, np.ndarray], level: float = 0.95):
    """Share of each seed's null values above the threshold from the other seeds."""
    shares = {}
    for seed, values in null_by_seed.items():
        others = [v for s, v in null_by_seed.items() if s != seed]
        threshold = threshold_from_null(others, level)
        shares[seed] = float((np.ravel(values) > threshold).mean())
    return shares
