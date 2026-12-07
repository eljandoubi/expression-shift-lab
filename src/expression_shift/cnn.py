"""Tiny sequence CNN over the two haplotypes around a gene start."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 1024
BASES = 4


@dataclass
class WindowData:
    """Oriented reference windows, per-gene SNP edits and phased haplotypes."""

    windows: np.ndarray
    edits: list
    haplotype: np.ndarray


def load_window_data(dataset, haplotype, length: int = WINDOW) -> WindowData:
    """Crop the stored windows to their centre and keep the edits inside the crop."""
    full = dataset["windows"].shape[1]
    start = (full - length) // 2
    pointer = dataset["edit_pointer"]
    edits = []
    for gene in range(len(dataset["windows"])):
        part = slice(pointer[gene], pointer[gene + 1])
        snp = dataset["edit_snp"][part]
        offset = dataset["edit_offset"][part]
        alt = dataset["edit_alt"][part]
        inside = (offset >= start) & (offset < start + length)
        edits.append((snp[inside], offset[inside] - start, alt[inside]))
    windows = dataset["windows"][:, start : start + length]
    return WindowData(windows, edits, haplotype)


def batch_codes(data: WindowData, rows, genes, genotype_rows=None) -> np.ndarray:
    """Base codes (batch, 2, length) with each individual's alt alleles applied."""
    codes = np.repeat(data.windows[genes][:, None, :], 2, axis=1)
    for b, (row, gene) in enumerate(zip(rows, genes, strict=True)):
        snp, offset, alt = data.edits[gene]
        if len(snp) == 0:
            continue
        source = row if genotype_rows is None else genotype_rows[row]
        carried = data.haplotype[snp, source] == 1
        for hap in (0, 1):
            codes[b, hap, offset[carried[:, hap]]] = alt[carried[:, hap]]
    return codes


def one_hot(codes: np.ndarray) -> torch.Tensor:
    """Codes (batch, 2, length) to floats (2 * batch, 4, length); unknowns are zeros."""
    hot = F.one_hot(torch.from_numpy(codes.astype(np.int64)), BASES + 1)[..., :BASES]
    return hot.reshape(-1, codes.shape[2], BASES).permute(0, 2, 1).float().contiguous()


class SequenceNet(nn.Module):
    """Shared convolution tower per haplotype; the two haplotype outputs are added."""

    def __init__(self):
        super().__init__()
        self.tower = nn.Sequential(
            nn.Conv1d(BASES, 16, 11, padding=5),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, hot):
        return self.tower(hot).view(-1, 2).sum(dim=1)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_predict(
    data: WindowData,
    y,
    train_rows,
    test_rows,
    seed: int,
    steps: int,
    batch: int = 128,
    learning_rate: float = 2e-3,
    genotype_rows=None,
    log=None,
):
    """Train on random (individual, gene) cells; predict all genes for test_rows."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_genes = y.shape[1]
    cells = y[np.ix_(train_rows, np.arange(n_genes))]
    centre, scale = float(cells.mean()), float(cells.std())
    net = SequenceNet()
    optimiser = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-2)
    started = time.time()
    for step in range(steps):
        rows = train_rows[rng.integers(0, len(train_rows), batch)]
        genes = rng.integers(0, n_genes, batch)
        hot = one_hot(batch_codes(data, rows, genes, genotype_rows))
        scaled = (y[rows, genes] - centre) / scale
        target = torch.from_numpy(scaled.astype(np.float32))
        optimiser.zero_grad()
        loss = ((net(hot) - target) ** 2).mean()
        loss.backward()
        optimiser.step()
        if log is not None and (step + 1) % 50 == 0:
            elapsed = time.time() - started
            log(f"step {step + 1}/{steps} loss {loss.item():.3f} {elapsed:.0f}s")
    net.eval()
    pred = np.empty((len(test_rows), n_genes), dtype=np.float32)
    pairs = [(r, g) for r in range(len(test_rows)) for g in range(n_genes)]
    with torch.no_grad():
        for first in range(0, len(pairs), 512):
            chunk = pairs[first : first + 512]
            rows = np.array([test_rows[r] for r, _ in chunk])
            genes = np.array([g for _, g in chunk])
            out = net(one_hot(batch_codes(data, rows, genes, genotype_rows))).numpy()
            for (r, g), value in zip(chunk, out, strict=True):
                pred[r, g] = value * scale + centre
    return pred, count_parameters(net)
