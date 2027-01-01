"""Markdown tables for the README, built only from the JSON files in results/."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

MODEL_NAMES = {
    "mean": "gene mean",
    "ridge": "ridge",
    "enet": "elastic net",
    "mlp": "MLP",
    "cnn": "sequence CNN",
}


def table(header: list[str], rows: list[list[str]]) -> str:
    """Render a markdown table."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def fixed(value: float) -> str:
    """Three decimals, without the minus sign of a value that rounds to zero."""
    text = f"{value:.3f}"
    return "0.000" if text == "-0.000" else text


def _undefined(value) -> bool:
    return value is None or math.isnan(value)


def ci(value: float, interval) -> str:
    """Value with its interval; n/a when undefined, a bare value when the ends match."""
    if _undefined(value):
        return "n/a"
    low, high = fixed(interval[0]), fixed(interval[1])
    if low == high:
        return fixed(value)
    if low.startswith("-") and float(high) > 0:
        high = f"+{high}"
    return f"{fixed(value)} ({low} to {high})"


def over_seeds(values) -> str:
    """Mean over seeds with the sample standard deviation, n/a when undefined."""
    if any(_undefined(v) for v in values):
        return "n/a"
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{fixed(statistics.fmean(values))} (sd {spread:.3f})"


def _counts(*values) -> list[str]:
    """Counts as integers when all are whole numbers, else with one decimal."""
    whole = all(v % 1 == 0 for v in values)
    return [f"{int(v)}" if whole else f"{v:.1f}" for v in values]


def count_over_seeds(values) -> str:
    """Mean count over seeds, with the range when the seeds differ."""
    low, high = min(values), max(values)
    mean = statistics.fmean(values)
    if low == high:
        return _counts(low)[0]
    first, last = _counts(low, high)
    return f"{mean:.1f} ({first} to {last})"


def _load(results: Path, name: str):
    path = results / name
    return json.loads(path.read_text()) if path.exists() else None


def main_tables(main, shuffled) -> str:
    scale = main["scale"]
    everyone, european = main["all_individuals"], main["european_only"]
    split = main["observed_variance"]
    head = (
        f"Scale: {scale['genes']} genes, {scale['individuals']} individuals "
        f"({scale['european']} European, {scale['african']} African), "
        f"{len(scale['seeds'])} seeds, {scale['folds']} folds per seed, "
        f"predictions pooled over the folds so each individual is predicted once."
    )
    rows = []
    for model in ("mean", "ridge", "enet"):
        s = everyone[model]
        null = shuffled["all_individuals"][model] if shuffled else None
        rows.append(
            [
                MODEL_NAMES[model],
                ci(s["mean_r"], s["mean_r_ci"]),
                f"{european[model]['mean_r']:.3f}",
                count_over_seeds(s["genes_at_least_threshold_by_seed"]),
                count_over_seeds(null["genes_at_least_threshold_by_seed"])
                if null
                else "n/a",
                f"{null['mean_r']:.3f}" if null else "n/a",
                ci(s["r2_vs_gene_mean"], s["r2_vs_gene_mean_ci"]),
            ]
        )
    first = table(
        [
            "model",
            "mean r over genes (95% CI over genes)",
            "mean r, European rows only",
            f"genes with r >= {everyone['mean']['threshold']}",
            "same count, shuffled genotype",
            "mean r, shuffled genotype",
            "R2 against the gene-mean model",
        ],
        rows,
    )
    rows = [
        [
            MODEL_NAMES[model],
            over_seeds(everyone[model]["r2_between_by_seed"]),
            over_seeds(everyone[model]["r2_within_by_seed"]),
            f"{everyone[model]['mean_gene_r2_within']:.3f}",
            over_seeds(everyone[model]["across_gene_r_by_seed"]),
        ]
        for model in ("mean", "ridge", "enet")
    ]
    second = table(
        [
            "model",
            "R2 on the between-gene part",
            "R2 on the within-gene part",
            "mean per-gene R2, within",
            "across-gene r of the gene means",
        ],
        rows,
    )
    note = (
        f"Observed variance: {split['between_share']:.3f} between genes and "
        f"{1 - split['between_share']:.3f} within genes."
    )
    return "\n\n".join([head, first, note, second])


def shuffled_table(shuffled) -> str:
    rows = []
    for model in ("mean", "ridge", "enet"):
        s = shuffled["all_individuals"][model]
        spread = shuffled["null_r_spread"][model]
        rows.append(
            [
                MODEL_NAMES[model],
                f"{s['mean_r']:.3f}",
                f"{spread['sd']:.3f}",
                f"{spread['p95']:.3f}",
                count_over_seeds(s["genes_at_least_threshold_by_seed"]),
            ]
        )
    header = [
        "model",
        "mean r",
        "sd of r over genes",
        "95th percentile of r",
        "genes at threshold",
    ]
    return table(header, rows)


def restricted_table(restricted, main) -> str:
    selected = restricted["selected_models"]
    rows = []
    for model in ("mean", "ridge", "enet"):
        rows.append(
            [
                MODEL_NAMES[model],
                over_seeds(selected[model]["mean_r_by_seed"]),
                over_seeds(selected[model]["mean_gene_r2_within_by_seed"]),
                f"{restricted['all_genes_reference'][model]['mean_r']:.3f}",
                f"{main['all_individuals'][model]['mean_gene_r2_within']:.3f}",
            ]
        )
    head = (
        f"Genes selected per seed: {restricted['genes_selected_by_seed']} of "
        f"{restricted['genes_total']} (inner-CV R2 of the elastic net above "
        f"{restricted['inner_cv_r2_threshold']:.4f}, the "
        f"{restricted['level']:.0%} point of the shuffled-genotype runs)."
    )
    header = [
        "model",
        "mean r, selected genes",
        "mean per-gene R2 within, selected genes",
        "mean r, all genes",
        "mean per-gene R2 within, all genes",
    ]
    return head + "\n\n" + table(header, rows)


def sample_size_table(sizes) -> str:
    order = [key for key in ("50", "100", "200", "all") if key in sizes["sizes"]]
    rows = []
    for key in order:
        models = sizes["sizes"][key]
        label = f"all ({sizes['full_training_size']})" if key == "all" else key
        rows.append(
            [label]
            + [
                ci(models[m]["mean_r"], models[m]["mean_r_ci"])
                for m in ("mean", "ridge", "enet")
            ]
            + [
                ci(models[m]["r2_vs_gene_mean"], models[m]["r2_vs_gene_mean_ci"])
                for m in ("ridge", "enet")
            ]
        )
    header = (
        ["training individuals"]
        + [f"mean r, {MODEL_NAMES[m]}" for m in ("mean", "ridge", "enet")]
        + [f"R2 against the gene mean, {MODEL_NAMES[m]}" for m in ("ridge", "enet")]
    )
    return f"Genes: {sizes['genes']}.\n\n" + table(header, rows)


def size_range(sizes) -> str:
    """Smallest and largest size as 'a to b', one number when they are equal."""
    low, high = min(sizes), max(sizes)
    return f"{low}" if low == high else f"{low} to {high}"


def ancestry_table(ancestry) -> str:
    """Three tables: correlation and squared error per fit, then the references."""
    models = ("mean", "ridge", "enet")
    folds = ancestry["within_european_per_fold"]
    african = ancestry["european_to_african"]
    null_folds = ancestry["european_null_per_fold"]
    null_pooled = ancestry["african_null"]
    sizes = folds["ridge"]["group_sizes"]
    n_african = ancestry["african_individuals"]
    level = folds["mean"]["threshold"]
    head = (
        f"Genes: {ancestry['genes']}. European: {ancestry['european_individuals']} "
        f"individuals in {len(sizes)} folds of {size_range(sizes)}, one fit per fold. "
        f"African: {n_african} individuals, one fit on all European individuals."
    )
    correlation = table(
        [
            "model",
            f"mean r, European per fold (n = {size_range(sizes)})",
            f"mean r, African (n = {n_african})",
            f"genes with r >= {level}, European per fold",
            f"genes with r >= {level}, African",
            "genes with a constant prediction, European per fold",
            "genes with a constant prediction, African",
        ],
        [
            [
                MODEL_NAMES[m],
                ci(folds[m]["mean_r"], folds[m]["mean_r_ci"]),
                ci(african[m]["mean_r"], african[m]["mean_r_ci"]),
                count_over_seeds(folds[m]["genes_at_least_threshold_by_seed"]),
                count_over_seeds(african[m]["genes_at_least_threshold_by_seed"]),
                count_over_seeds(folds[m]["n_constant_by_seed"]),
                count_over_seeds(african[m]["n_constant_by_seed"]),
            ]
            for m in models
        ],
    )
    squared_error = table(
        [
            "model",
            "R2 within, European per fold",
            "R2 within, African",
            "mean per-gene R2 within, European per fold",
            "mean per-gene R2 within, African",
            "R2 against the gene-mean model, European per fold",
            "R2 against the gene-mean model, African",
        ],
        [
            [
                MODEL_NAMES[m],
                over_seeds(folds[m]["r2_within_by_seed"]),
                over_seeds(african[m]["r2_within_by_seed"]),
                fixed(folds[m]["mean_gene_r2_within"]),
                fixed(african[m]["mean_gene_r2_within"]),
                ci(folds[m]["r2_vs_gene_mean"], folds[m]["r2_vs_gene_mean_ci"]),
                ci(african[m]["r2_vs_gene_mean"], african[m]["r2_vs_gene_mean_ci"]),
            ]
            for m in models
        ],
    )
    pooled = "pooled protocol, not comparable"
    references = table(
        [
            "model",
            "mean r, European per fold, shuffled genotype",
            f"genes with r >= {level}, European per fold, shuffled genotype",
            f"mean r, African, shuffled genotype ({pooled})",
            f"genes with r >= {level}, African, shuffled genotype ({pooled}, "
            f"n = {n_african})",
        ],
        [
            [
                MODEL_NAMES[m],
                fixed(null_folds[m]["mean_r"]),
                count_over_seeds(null_folds[m]["genes_at_least_threshold_by_seed"]),
                fixed(null_pooled[m]["mean_r"]),
                count_over_seeds(null_pooled[m]["genes_at_least_threshold_by_seed"]),
            ]
            for m in models
        ],
    )
    return "\n\n".join(
        [
            head,
            "Correlation. Each European fold is scored on its own and the fold "
            "scores are averaged, so no correlation pools predictions from "
            "different fits, and none does for the African individuals.",
            correlation,
            "Squared error on the same evaluations. R2 within centres observations "
            "and predictions on the means of the individuals scored, which no model "
            "knows in advance. R2 against the gene-mean model does not.",
            squared_error,
            "References without signal (genotype rows shuffled). The European "
            "columns are scored fold by fold like the tables above. The African "
            "columns pool the predictions of the folds of the main protocol and are "
            "not a fit on European individuals applied to African ones.",
            references,
        ]
    )


def mlp_table(mlp) -> str:
    rows = []
    entries = [(MODEL_NAMES[m], mlp["models"][m]) for m in ("mean", "ridge", "enet")]
    entries.append((MODEL_NAMES["mlp"], mlp["models"]["mlp"]))
    for m in ("ridge", "enet", "mlp"):
        if "shuffled" in mlp:
            entries.append((f"{MODEL_NAMES[m]}, shuffled genotype", mlp["shuffled"][m]))
    for name, s in entries:
        rows.append(
            [
                name,
                ci(s["mean_r"], s["mean_r_ci"]),
                count_over_seeds(s["genes_at_least_threshold_by_seed"]),
                f"{s['mean_gene_r2_within']:.3f}",
                ci(s["r2_vs_gene_mean"], s["r2_vs_gene_mean_ci"]),
            ]
        )
    threshold = mlp["models"]["mean"]["threshold"]
    header = [
        "model",
        "mean r (95% CI over genes)",
        f"genes with r >= {threshold}",
        "mean per-gene R2, within",
        "R2 against the gene-mean model",
    ]
    head = f"Genes: {mlp['genes']} of {mlp['genes_total']} (a regular subset)."
    return head + "\n\n" + table(header, rows)


def cnn_table(cnn) -> str:
    names = {**MODEL_NAMES, "cnn_shuffled": "sequence CNN, shuffled genotype"}
    rows = []
    for model in ("mean", "ridge", "enet", "cnn", "cnn_shuffled"):
        if model not in cnn["models"]:
            continue
        s = cnn["models"][model]
        rows.append(
            [
                names[model],
                over_seeds(s["mean_r_by_seed"]),
                count_over_seeds(s["genes_at_least_threshold_by_seed"]),
                count_over_seeds(s["n_constant_by_seed"]),
                over_seeds(s["r2_between_by_seed"]),
                over_seeds(s["r2_within_by_seed"]),
                over_seeds(s["mean_gene_r2_within_by_seed"]),
                over_seeds(s["across_gene_r_by_seed"]),
            ]
        )
    header = [
        "model",
        "mean r over genes",
        "genes at threshold",
        "genes with a constant prediction",
        "R2 on the between-gene part",
        "R2 on the within-gene part",
        "mean per-gene R2, within",
        "across-gene r of the gene means",
    ]
    sizes = cnn["models"]["mean"]["n_individuals_by_seed"]
    head = (
        f"{cnn['parameters']} parameters, {cnn['window']} bp window, {cnn['steps']} "
        f"steps of {cnn['batch']} cells. One held-out fold per seed (seeds "
        f"{', '.join(str(s) for s in cnn['seeds'])}; {count_over_seeds(sizes)} "
        f"individuals each); every model is scored on the same rows."
    )
    return head + "\n\n" + table(header, rows)


def sections(results: Path) -> list[str]:
    """Every table section the results folder can fill, in README order."""
    main = _load(results, "main.json")
    shuffled = _load(results, "shuffled.json")
    parts = []
    if main:
        parts.append(
            "### Held-out individuals, all genes\n\n" + main_tables(main, shuffled)
        )
    if shuffled:
        parts.append("### Shuffled genotype control\n\n" + shuffled_table(shuffled))
    restricted = _load(results, "restricted.json")
    if main and restricted:
        parts.append(
            "### Genes with a plausible cis signal\n\n"
            + restricted_table(restricted, main)
        )
    sizes = _load(results, "sample_size.json")
    if sizes:
        parts.append("### Training size\n\n" + sample_size_table(sizes))
    ancestry = _load(results, "ancestry.json")
    if ancestry:
        parts.append("### Ancestry shift\n\n" + ancestry_table(ancestry))
    mlp = _load(results, "mlp.json")
    if mlp:
        parts.append("### Small MLP\n\n" + mlp_table(mlp))
    cnn = _load(results, "cnn.json")
    if cnn:
        parts.append("### Sequence CNN\n\n" + cnn_table(cnn))
    return parts


def render(results: Path) -> str:
    """All sections joined, ready to paste into the README."""
    return "\n\n".join(sections(results)) + "\n"
