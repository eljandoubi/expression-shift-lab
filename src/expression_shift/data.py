"""Readers for the expression table, the sample panel and the refGene starts."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np


def open_text(path):
    """Open a plain or gzip compressed text file for reading."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path)


def read_panel(path) -> dict[str, tuple[str, str]]:
    """Map each sample id to its population and super population."""
    panel = {}
    with open_text(path) as handle:
        next(handle)
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3 and fields[0]:
                panel[fields[0]] = (fields[1], fields[2])
    return panel


def read_expression(path, chrom: str):
    """Read one chromosome: ids, starts, sample ids and a (genes, samples) matrix."""
    ids, coords, rows = [], [], []
    with open_text(path) as handle:
        header = handle.readline().rstrip("\n").split("\t")
        samples = header[4:]
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if fields[2] != chrom:
                continue
            ids.append(fields[0])
            coords.append(int(fields[3]))
            rows.append(np.asarray(fields[4:], dtype=np.float64))
    return ids, np.asarray(coords), samples, np.vstack(rows)


def read_refgene_starts(path, chrom: str):
    """Sorted unique (start, strand) pairs of transcripts, strand as +1 or -1."""
    pairs = []
    with open_text(path) as handle:
        for line in handle:
            fields = line.split("\t")
            if fields[2] != chrom:
                continue
            tx_start, tx_end = int(fields[4]), int(fields[5])
            if fields[3] == "+":
                pairs.append((tx_start + 1, 1))
            else:
                pairs.append((tx_end, -1))
    table = np.unique(np.asarray(pairs, dtype=np.int64), axis=0)
    return table[:, 0], table[:, 1]


def match_starts(coords: np.ndarray, starts: np.ndarray, max_distance: int):
    """Index of the nearest refGene start to each coordinate, -1 when too far."""
    idx = np.searchsorted(starts, coords)
    left = np.clip(idx - 1, 0, len(starts) - 1)
    right = np.clip(idx, 0, len(starts) - 1)
    pick_left = np.abs(coords - starts[left]) <= np.abs(starts[right] - coords)
    nearest = np.where(pick_left, left, right)
    return np.where(np.abs(starts[nearest] - coords) <= max_distance, nearest, -1)


def make_phenotype(values: np.ndarray, lower: float = 0.01, upper: float = 0.99):
    """Arcsinh of (individuals, genes) values, each gene clipped to its quantiles."""
    y = np.arcsinh(values)
    low = np.quantile(y, lower, axis=0)
    high = np.quantile(y, upper, axis=0)
    return np.clip(y, low, high)


def align_samples(expression_samples: list[str], panel: dict[str, tuple[str, str]]):
    """Positions of expression samples found in the panel and their super population."""
    keep = [i for i, name in enumerate(expression_samples) if name in panel]
    labels = [panel[expression_samples[i]][1] for i in keep]
    return np.asarray(keep), np.asarray(labels)
