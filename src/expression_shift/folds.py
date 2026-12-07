"""Fold assignment, inner splits and subsampling."""

from __future__ import annotations

import numpy as np


def stratified_folds(labels, n_folds: int, seed: int) -> np.ndarray:
    """Fold index of each individual, balanced within every label."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    folds = np.empty(len(labels), dtype=np.int64)
    offset = 0
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        rng.shuffle(members)
        folds[members] = (np.arange(len(members)) + offset) % n_folds
        offset += len(members)
    return folds


def inner_folds(n: int, n_folds: int, seed: int):
    """Random k-fold split of range(n) as (train, validation) index pairs."""
    order = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(order, n_folds)
    return [
        (np.concatenate(parts[:i] + parts[i + 1 :]), parts[i]) for i in range(n_folds)
    ]


def subsample(indices, size: int, seed: int) -> np.ndarray:
    """Sorted random subset of the indices, or all of them when size covers them."""
    indices = np.asarray(indices)
    if size >= len(indices):
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=size, replace=False))
