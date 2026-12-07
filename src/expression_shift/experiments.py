"""Job lists for the experiments: CV, shuffled control, sample sizes and ancestry."""

from __future__ import annotations

import numpy as np

from expression_shift import folds
from expression_shift.pipeline import Job


def cv_jobs(super_pop, seeds, n_folds: int = 5, shuffle: bool = False, train_size=None):
    """Grouped CV jobs per seed, with optional permuted genotype rows or fewer rows."""
    n = len(super_pop)
    jobs = []
    for seed in seeds:
        assignment = folds.stratified_folds(super_pop, n_folds, seed)
        rows = np.random.default_rng([seed, 7]).permutation(n) if shuffle else None
        for k in range(n_folds):
            train = np.flatnonzero(assignment != k)
            if train_size is not None:
                train = folds.subsample(train, train_size, seed * 1000 + k)
            held_out = {"heldout": np.flatnonzero(assignment == k)}
            jobs.append(Job(f"s{seed}f{k}", train, held_out, seed, rows))
    return jobs


def ancestry_jobs(super_pop, seeds, n_folds: int = 5):
    """CV inside the European individuals plus one fit on all of them tested on AFR."""
    super_pop = np.asarray(super_pop)
    european = np.flatnonzero(super_pop == "EUR")
    african = np.flatnonzero(super_pop == "AFR")
    jobs = []
    for seed in seeds:
        assignment = folds.stratified_folds(np.zeros(len(european)), n_folds, seed)
        for k in range(n_folds):
            train = european[assignment != k]
            tests = {"eur": european[assignment == k]}
            jobs.append(Job(f"s{seed}e{k}", train, tests, seed))
        jobs.append(Job(f"s{seed}all", european, {"afr": african}, seed))
    return jobs
