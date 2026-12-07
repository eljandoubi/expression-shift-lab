"""Train the sequence CNN on one held-out fold per seed and store its predictions."""

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from expression_shift import cnn, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    arrays = np.load(args.data / "dataset.npz")
    haplotype = np.load(args.data / "seq_haplotype.npy")
    data = cnn.load_window_data(arrays, haplotype)
    y, super_pop = arrays["y"], arrays["super_pop"]
    args.work.mkdir(parents=True, exist_ok=True)
    tag = "cnn-shuffled" if args.shuffle else "cnn"
    for seed in args.seeds:
        assignment = folds.stratified_folds(super_pop, 5, seed)
        test, train = np.flatnonzero(assignment == 0), np.flatnonzero(assignment != 0)
        permutation = np.random.default_rng([seed, 7]).permutation(len(y))
        started = time.time()
        prefix = f"seed {seed}"
        pred, parameters = cnn.train_predict(
            data,
            y,
            train,
            test,
            seed,
            args.steps,
            args.batch,
            genotype_rows=permutation if args.shuffle else None,
            log=lambda line, prefix=prefix: print(f"{prefix} {line}", flush=True),
        )
        record = {
            "seed": seed,
            "test_rows": test,
            "pred": pred,
            "parameters": parameters,
            "steps": args.steps,
            "batch": args.batch,
            "window": int(data.windows.shape[1]),
            "shuffled": args.shuffle,
            "seconds": time.time() - started,
        }
        path = args.work / f"{tag}-s{seed}.pkl"
        with open(path, "wb") as handle:
            pickle.dump(record, handle)
        print(path, flush=True)


if __name__ == "__main__":
    main()
