"""Compute the tables of the study from stored predictions and write results/."""

import argparse
import csv
import json
import pickle
import statistics
from pathlib import Path

import numpy as np

from expression_shift import metrics, pipeline, selection, summarize

MODELS = ("mean", "ridge", "enet")
LEVEL = 0.95
MIN_FOLDS = 3
MIN_ROWS = 100
SIZES = (50, 100, 200)


def load(work: Path, name: str):
    with open(work / f"{name}.pkl", "rb") as handle:
        return pickle.load(handle)


def pooled_models(result, test, n, models=MODELS):
    return {m: pipeline.pooled(result, m, test, n) for m in models}


def columns(preds, cols):
    return {
        m: {s: a[:, cols] for s, a in by_seed.items()} for m, by_seed in preds.items()
    }


def score_models(y, preds, rows=None, models=MODELS, groups=None):
    """Summary dict and per-gene arrays per model, compared with the mean model."""
    summaries, arrays = {}, {}
    for model in models:
        summaries[model], arrays[model] = summarize.model_scores(
            y, preds[model], rows=rows, mean_preds=preds["mean"], groups=groups
        )
    return summaries, arrays


def paired(arrays, a, b):
    mean, low, high = metrics.bootstrap_mean_difference(arrays[a]["r"], arrays[b]["r"])
    return {"mean": mean, "ci": [low, high]}


def prepare_main(ctx):
    y, n, super_pop = ctx["y"], ctx["n"], ctx["super_pop"]
    result = load(ctx["work"], "main")
    preds = pooled_models(result, "heldout", n)
    everyone, arrays = score_models(y, preds)
    european, _ = score_models(y, preds, rows=super_pop == "EUR")
    seeds = sorted({job.seed for job in result.jobs})
    ctx["main"], ctx["main_preds"], ctx["main_arrays"] = result, preds, arrays
    return {
        "scale": {
            "genes": int(y.shape[1]),
            "individuals": n,
            "european": int((super_pop == "EUR").sum()),
            "african": int((super_pop == "AFR").sum()),
            "seeds": seeds,
            "folds": len(result.jobs) // len(seeds),
        },
        "observed_variance": metrics.variance_split(y),
        "all_individuals": everyone,
        "european_only": european,
        "paired_difference_in_r": {
            "enet_minus_ridge": paired(arrays, "enet", "ridge"),
            "ridge_minus_mean": paired(arrays, "ridge", "mean"),
            "enet_minus_mean": paired(arrays, "enet", "mean"),
        },
    }


def prepare_shuffled(ctx):
    y, n, super_pop = ctx["y"], ctx["n"], ctx["super_pop"]
    result = load(ctx["work"], "shuffled")
    preds = pooled_models(result, "heldout", n)
    everyone, arrays = score_models(y, preds)
    european, _ = score_models(y, preds, rows=super_pop == "EUR")
    african, _ = score_models(y, preds, rows=super_pop == "AFR")
    ctx["shuffled"], ctx["shuffled_preds"], ctx["shuffled_arrays"] = (
        result,
        preds,
        arrays,
    )
    return {
        "all_individuals": everyone,
        "european_only": european,
        "african_only": african,
        "null_r_spread": {m: summarize.null_quantiles(arrays[m]["r"]) for m in MODELS},
    }


def restricted_section(ctx):
    y, n = ctx["y"], ctx["n"]
    shuffled = ctx["shuffled"]
    null_by_seed = {}
    for j, job in enumerate(shuffled.jobs):
        null_by_seed.setdefault(job.seed, []).append(shuffled.cv_r2[("enet", j)])
    null_by_seed = {s: np.concatenate(v) for s, v in null_by_seed.items()}
    threshold = selection.threshold_from_null(list(null_by_seed.values()), LEVEL)
    masks, kept = selection.selection_masks(
        ctx["main"], "enet", threshold, n, MIN_FOLDS
    )
    selected = {}
    for model in MODELS:
        r_means, within_means = [], []
        for seed, mask in masks.items():
            pred = ctx["main_preds"][model][seed]
            r_means.append(
                float(np.nanmean(metrics.pearson_by_gene(y, pred, mask, MIN_ROWS)))
            )
            within = metrics.within_r2_by_gene(y, pred, mask, MIN_ROWS)
            within_means.append(float(np.nanmean(within)))
        selected[model] = {
            "mean_r_by_seed": r_means,
            "mean_gene_r2_within_by_seed": within_means,
        }
    return {
        "level": LEVEL,
        "min_folds": MIN_FOLDS,
        "inner_cv_r2_threshold": threshold,
        "genes_selected_by_seed": [int(kept[s].sum()) for s in sorted(kept)],
        "genes_total": int(y.shape[1]),
        "selected_models": selected,
        "all_genes_reference": {
            m: {"mean_r": float(np.nanmean(a["r"]))}
            for m, a in ctx["main_arrays"].items()
        },
        "null_exceedance_leave_one_seed_out": selection.leave_one_seed_out(
            null_by_seed, LEVEL
        ),
    }


def sample_size_section(ctx):
    y, n = ctx["y"], ctx["n"]
    sizes = {}
    for size in SIZES:
        result = load(ctx["work"], f"sample-size-{size}")
        cols = np.searchsorted(ctx["main"].genes, result.genes)
        sizes[str(size)], _ = score_models(
            y[:, cols], pooled_models(result, "heldout", n)
        )
    sizes["all"], _ = score_models(y[:, cols], columns(ctx["main_preds"], cols))
    full = statistics.median(len(job.train) for job in ctx["main"].jobs)
    return {"genes": int(len(cols)), "full_training_size": int(full), "sizes": sizes}


def ancestry_section(ctx):
    y, n, super_pop = ctx["y"], ctx["n"], ctx["super_pop"]
    result = load(ctx["work"], "ancestry")
    cols = np.searchsorted(ctx["main"].genes, result.genes)
    european, african = super_pop == "EUR", super_pop == "AFR"
    scored = y[:, cols]
    inside = pooled_models(result, "eur", n)
    within, _ = score_models(scored, inside, rows=european)
    folds = pipeline.fold_groups(result, "eur")
    per_fold, _ = score_models(scored, inside, groups=folds)
    shifted, _ = score_models(scored, pooled_models(result, "afr", n), rows=african)
    null = columns(ctx["shuffled_preds"], cols)
    chance, _ = score_models(scored, null, rows=african)
    null_folds = pipeline.fold_groups(ctx["shuffled"], "heldout", european)
    null_per_fold, _ = score_models(scored, null, groups=null_folds)
    return {
        "genes": int(len(cols)),
        "european_individuals": int(european.sum()),
        "african_individuals": int(african.sum()),
        "within_european": within,
        "within_european_per_fold": per_fold,
        "european_to_african": shifted,
        "african_null": chance,
        "european_null_per_fold": null_per_fold,
        "variance_split": {
            "european": metrics.variance_split(y[european][:, cols]),
            "african": metrics.variance_split(y[african][:, cols]),
        },
    }


def mlp_section(ctx):
    y, n = ctx["y"], ctx["n"]
    result = load(ctx["work"], "mlp")
    cols = np.searchsorted(ctx["main"].genes, result.genes)
    models = (*MODELS, "mlp")
    preds = columns(ctx["main_preds"], cols)
    preds["mlp"] = pipeline.pooled(result, "mlp", "heldout", n)
    summaries, _ = score_models(y[:, cols], preds, models=models)
    out = {
        "genes": int(len(cols)),
        "genes_total": int(len(ctx["main"].genes)),
        "models": summaries,
    }
    path = ctx["work"] / "mlp-shuffled.pkl"
    if path.exists():
        null = columns(ctx["shuffled_preds"], cols)
        null["mlp"] = pipeline.pooled(
            load(ctx["work"], "mlp-shuffled"), "mlp", "heldout", n
        )
        out["shuffled"], _ = score_models(y[:, cols], null, models=models)
    return out


def average_over_seeds(summaries):
    """Combine one-seed summaries into lists over seeds and their means."""
    by_seed = {
        "mean_r_by_seed": [s["mean_r"] for s in summaries],
        "r2_between_by_seed": [s["r2_between_by_seed"][0] for s in summaries],
        "r2_within_by_seed": [s["r2_within_by_seed"][0] for s in summaries],
        "across_gene_r_by_seed": [s["across_gene_r_by_seed"][0] for s in summaries],
        "genes_at_least_threshold_by_seed": [
            s["genes_at_least_threshold_by_seed"][0] for s in summaries
        ],
        "mean_gene_r2_within_by_seed": [s["mean_gene_r2_within"] for s in summaries],
        "n_individuals_by_seed": [s["n_individuals"] for s in summaries],
        "n_genes_scored_by_seed": [s["n_genes_scored"] for s in summaries],
        "n_constant_by_seed": [s["n_constant_by_seed"][0] for s in summaries],
    }
    by_seed["mean_r"] = statistics.fmean(by_seed["mean_r_by_seed"])
    return by_seed


def cnn_records(work: Path, tag: str):
    return [load(work, path.stem) for path in sorted(work.glob(f"{tag}-s[0-9]*.pkl"))]


def cnn_section(ctx):
    y, n = ctx["y"], ctx["n"]
    out = {"models": {}}
    for tag, key in (("cnn", "cnn"), ("cnn-shuffled", "cnn_shuffled")):
        records = cnn_records(ctx["work"], tag)
        if not records:
            continue
        per_model = {m: [] for m in (*MODELS, key)}
        for record in records:
            seed, test = record["seed"], record["test_rows"]
            rows = np.zeros(n, dtype=bool)
            rows[test] = True
            full = np.full(y.shape, np.nan, dtype=np.float32)
            full[test] = record["pred"]
            preds = {m: {seed: ctx["main_preds"][m][seed]} for m in MODELS}
            preds[key] = {seed: full}
            summaries, _ = score_models(y, preds, rows=rows, models=(*MODELS, key))
            for model, summary in summaries.items():
                per_model[model].append(summary)
        for model, summaries in per_model.items():
            if tag == "cnn" or model == key:
                out["models"][model] = average_over_seeds(summaries)
        out["window"] = records[0]["window"]
        out["parameters"] = records[0]["parameters"]
        out["steps"] = records[0]["steps"]
        out["batch"] = records[0]["batch"]
        out["seeds"] = [r["seed"] for r in records]
        out["heldout_fold"] = 0
    return out


def write_csv(ctx, path: Path):
    arrays = ctx["dataset"]
    header = ["gene_id", "tss", "strand", "stored_snps"]
    header += [f"r_{m}" for m in MODELS] + [f"r_{m}_shuffled" for m in MODELS]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for k, gene in enumerate(ctx["main"].genes):
            row = [
                str(arrays["gene_ids"][gene]),
                int(arrays["tss"][gene]),
                int(arrays["strand"][gene]),
                int(arrays["cis_hi"][gene] - arrays["cis_lo"][gene]),
            ]
            row += [round(float(ctx["main_arrays"][m]["r"][k]), 4) for m in MODELS]
            row += [round(float(ctx["shuffled_arrays"][m]["r"][k]), 4) for m in MODELS]
            writer.writerow(row)


SECTIONS = {
    "restricted": ("restricted.json", restricted_section),
    "sample_size": ("sample_size.json", sample_size_section),
    "ancestry": ("ancestry.json", ancestry_section),
    "mlp": ("mlp.json", mlp_section),
    "cnn": ("cnn.json", cnn_section),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--sections", nargs="+", default=list(SECTIONS))
    args = parser.parse_args()
    dataset = np.load(args.data / "dataset.npz")
    genes = load(args.work, "main").genes
    ctx = {
        "dataset": dataset,
        "work": args.work,
        "y": dataset["y"][:, genes].astype(float),
        "n": dataset["y"].shape[0],
        "super_pop": dataset["super_pop"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {"main.json": prepare_main(ctx), "shuffled.json": prepare_shuffled(ctx)}
    for name in args.sections:
        filename, build = SECTIONS[name]
        outputs[filename] = build(ctx)
    for filename, content in outputs.items():
        (args.out / filename).write_text(json.dumps(content, indent=2) + "\n")
        print(args.out / filename)
    write_csv(ctx, args.out / "per_gene.csv")


if __name__ == "__main__":
    main()
