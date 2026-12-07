"""Run one experiment over the processed data and store its raw predictions."""

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from expression_shift import experiments, mlp, pipeline

LINEAR = ("mean", "ridge", "enet")
CHOICES = ("main", "shuffled", "sample-size", "ancestry", "mlp", "mlp-shuffled")


def plan(name, super_pop, seeds, sizes):
    """Return (label, jobs) pairs for one experiment."""
    if name in ("main", "mlp"):
        return [(name, experiments.cv_jobs(super_pop, seeds))]
    if name in ("shuffled", "mlp-shuffled"):
        return [(name, experiments.cv_jobs(super_pop, seeds, shuffle=True))]
    if name == "ancestry":
        return [(name, experiments.ancestry_jobs(super_pop, seeds))]
    return [
        (f"sample-size-{size}", experiments.cv_jobs(super_pop, seeds, train_size=size))
        for size in sizes
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=CHOICES)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--gene-stride", type=int, default=1)
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    args = parser.parse_args()
    arrays = np.load(args.data / "dataset.npz")
    genes = np.arange(0, len(arrays["gene_ids"]), args.gene_stride)
    use_mlp = args.experiment.startswith("mlp")
    models = ("mlp",) if use_mlp else LINEAR
    extra = {"mlp": mlp.mlp_fit} if use_mlp else None
    args.work.mkdir(parents=True, exist_ok=True)
    super_pop = arrays["super_pop"]
    for label, jobs in plan(args.experiment, super_pop, args.seeds, args.sizes):
        started = time.time()
        result = pipeline.run(
            args.data / "dataset.npz",
            args.data / "cis_dosage.npy",
            jobs,
            models,
            genes=genes,
            workers=args.workers,
            extra_fitters=extra,
            label=label,
        )
        path = args.work / f"{label}.pkl"
        with open(path, "wb") as handle:
            pickle.dump(result, handle)
        print(f"{path} {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
