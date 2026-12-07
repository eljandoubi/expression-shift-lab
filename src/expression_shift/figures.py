"""Figures for the README, drawn from results/per_gene.csv and the JSON files."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAMES = {"mean": "gene mean", "ridge": "ridge", "enet": "elastic net"}


def read_per_gene(path) -> dict[str, np.ndarray]:
    """Numeric columns of the per-gene table by name."""
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    keys = [key for key in rows[0] if key != "gene_id"]
    return {key: np.array([float(row[key]) for row in rows]) for key in keys}


def plot_correlations(per_gene, path, threshold: float = 0.2):
    """Histogram of per-gene held-out correlations beside the shuffled-genotype ones."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    bins = np.linspace(-0.4, 0.8, 49)
    for key, label in (
        ("r_enet", "elastic net"),
        ("r_enet_shuffled", "elastic net, shuffled genotype"),
        ("r_mean", "gene mean"),
    ):
        ax.hist(per_gene[key], bins=bins, histtype="step", linewidth=1.6, label=label)
    ax.axvline(threshold, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("across-individual correlation of one gene on held-out individuals")
    ax.set_ylabel("number of genes")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_sample_size(sizes, path):
    """Mean per-gene correlation against the number of training individuals."""
    keys = [k for k in ("50", "100", "200", "all") if k in sizes["sizes"]]
    x = [int(k) if k != "all" else sizes["full_training_size"] for k in keys]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for model, offset in (("ridge", 0.98), ("enet", 1.02)):
        stats = [sizes["sizes"][k][model] for k in keys]
        mean = np.array([s["mean_r"] for s in stats])
        low = np.array([s["mean_r_ci"][0] for s in stats])
        high = np.array([s["mean_r_ci"][1] for s in stats])
        ax.errorbar(
            np.array(x) * offset,
            mean,
            yerr=[mean - low, high - mean],
            marker="o",
            capsize=3,
            label=NAMES[model],
        )
    gene_mean = [sizes["sizes"][k]["mean"]["mean_r"] for k in keys]
    ax.plot(x, gene_mean, marker="s", linestyle="--", color="grey", label="gene mean")
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_xlabel("training individuals")
    ax.set_ylabel("mean correlation over genes")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_variance_parts(parts: dict[str, tuple[float, float]], path):
    """R2 on the between-gene and within-gene parts of the variance for each model."""
    names = list(parts)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    between = ax.bar(x - 0.2, [parts[n][0] for n in names], 0.4, label="between genes")
    within = ax.bar(x + 0.2, [parts[n][1] for n in names], 0.4, label="within genes")
    ax.bar_label(between, fmt="%.3f", fontsize=8)
    ax.bar_label(within, fmt="%.3f", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, names)
    ax.set_ylim(top=1.25)
    ax.set_ylabel("R2 on held-out individuals")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def variance_parts_from_results(results: Path) -> dict[str, tuple[float, float]]:
    """Seed-averaged R2 pairs from main.json, plus the CNN when its file exists."""
    main = json.loads((results / "main.json").read_text())["all_individuals"]
    parts = {
        NAMES[m]: (
            statistics.fmean(main[m]["r2_between_by_seed"]),
            statistics.fmean(main[m]["r2_within_by_seed"]),
        )
        for m in ("mean", "ridge", "enet")
    }
    cnn_path = results / "cnn.json"
    if cnn_path.exists():
        cnn = json.loads(cnn_path.read_text())["models"]["cnn"]
        parts["sequence CNN"] = (
            statistics.fmean(cnn["r2_between_by_seed"]),
            statistics.fmean(cnn["r2_within_by_seed"]),
        )
    return parts
