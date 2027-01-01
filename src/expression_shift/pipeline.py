"""Run the per-gene models over train and test jobs, one gene at a time."""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from expression_shift import folds as foldlib
from expression_shift import linear

INNER_FOLDS = 5
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
)

FITTERS = {
    "mean": lambda xt, yt, xs, pairs, seed: linear.mean_fit(yt, len(xs)),
    "ridge": lambda xt, yt, xs, pairs, seed: linear.ridge_fit(xt, yt, xs, pairs),
    "enet": lambda xt, yt, xs, pairs, seed: linear.enet_fit(xt, yt, xs, pairs),
}


@dataclass
class Job:
    """Fit every gene on the train individuals and predict each named test set."""

    name: str
    train: np.ndarray
    tests: dict[str, np.ndarray]
    seed: int
    genotype_rows: np.ndarray | None = None


@dataclass
class GeneData:
    """Phenotypes (individuals by genes) and the cis dosages (SNPs by individuals)."""

    y: np.ndarray
    dosage: np.ndarray
    cis_lo: np.ndarray
    cis_hi: np.ndarray


@dataclass
class RunResult:
    """Predictions and inner-CV statistics for every model, job and gene."""

    jobs: list[Job]
    models: tuple[str, ...]
    genes: np.ndarray
    pred: dict[tuple[str, int, str], np.ndarray]
    cv_r2: dict[tuple[str, int], np.ndarray]
    size: dict[tuple[str, int], np.ndarray]
    failures: list = field(default_factory=list)


def fit_gene(data: GeneData, gene: int, jobs, models, extra_fitters=None):
    """Fit one gene for every job and model; returns (results, failures)."""
    fitters = {**FITTERS, **(extra_fitters or {})}
    block = np.asarray(data.dosage[data.cis_lo[gene] : data.cis_hi[gene]])
    y = data.y[:, gene].astype(np.float64)
    out, failures = {}, []
    for j, job in enumerate(jobs):
        genotype = block if job.genotype_rows is None else block[:, job.genotype_rows]
        names = list(job.tests)
        sizes = [len(job.tests[name]) for name in names]
        test_rows = np.concatenate([job.tests[name] for name in names])
        x_train, x_test = linear.standardise(
            genotype[:, job.train].T.astype(np.float32),
            genotype[:, test_rows].T.astype(np.float32),
        )
        seed = int(np.random.SeedSequence([job.seed, j, gene]).generate_state(1)[0])
        pairs = foldlib.inner_folds(len(job.train), INNER_FOLDS, seed)
        for model in models:
            try:
                fit = fitters[model](x_train, y[job.train], x_test, pairs, seed)
            except (ValueError, np.linalg.LinAlgError) as error:
                failures.append((gene, j, model, str(error)[:100]))
                fit = linear.mean_fit(y[job.train], len(x_test))
            parts = np.split(fit.pred, np.cumsum(sizes)[:-1])
            out[(model, j)] = (
                dict(zip(names, parts, strict=True)),
                fit.cv_r2,
                fit.size,
            )
    return out, failures


_WORKER: dict = {}


def _init_worker(dataset_path, dosage_path, jobs, models, extra_fitters):
    arrays = np.load(dataset_path)
    dosage = np.load(dosage_path, mmap_mode="r")
    _WORKER["data"] = GeneData(arrays["y"], dosage, arrays["cis_lo"], arrays["cis_hi"])
    _WORKER.update(jobs=jobs, models=models, extra=extra_fitters)


def _run_one(gene: int):
    return fit_gene(
        _WORKER["data"], gene, _WORKER["jobs"], _WORKER["models"], _WORKER["extra"]
    )


def _assemble(jobs, models, genes, outputs, failures) -> RunResult:
    pred, cv_r2, size = {}, {}, {}
    for model in models:
        for j, job in enumerate(jobs):
            for name in job.tests:
                columns = [out[(model, j)][0][name] for out in outputs]
                pred[(model, j, name)] = np.stack(columns, axis=1).astype(np.float32)
            cv_r2[(model, j)] = np.array([out[(model, j)][1] for out in outputs])
            size[(model, j)] = np.array([out[(model, j)][2] for out in outputs])
    return RunResult(
        jobs, tuple(models), np.asarray(genes), pred, cv_r2, size, failures
    )


def run(
    dataset_path,
    dosage_path,
    jobs,
    models,
    genes=None,
    workers: int = 1,
    extra_fitters=None,
    label: str = "run",
) -> RunResult:
    """Fit all genes (or the given ones) for every job, in worker processes if asked."""
    dataset_path, dosage_path = Path(dataset_path), Path(dosage_path)
    n_genes = np.load(dataset_path)["y"].shape[1]
    genes = np.arange(n_genes) if genes is None else np.asarray(genes)
    initargs = (dataset_path, dosage_path, jobs, tuple(models), extra_fitters)
    started = time.time()
    outputs, failures = [], []
    if workers <= 1:
        _init_worker(*initargs)
        results = map(_run_one, map(int, genes))
        pool = None
    else:
        for variable in THREAD_VARIABLES:
            os.environ[variable] = "1"
        pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=initargs)
        results = pool.map(_run_one, map(int, genes), chunksize=1)
    try:
        for done, (out, failed) in enumerate(results, 1):
            outputs.append(out)
            failures.extend(failed)
            if done % 25 == 0 or done == len(genes):
                elapsed = time.time() - started
                print(
                    f"{label}: {done}/{len(genes)} genes, {elapsed:.0f}s",
                    file=sys.stderr,
                )
    finally:
        if pool is not None:
            pool.shutdown()
    print(f"{label}: {len(failures)} fits fell back to the gene mean", file=sys.stderr)
    return _assemble(jobs, models, genes, outputs, failures)


def fold_groups(result: RunResult, test: str, keep=None):
    """Per seed, the held-out rows of each fold, only those where keep is true."""
    groups = {}
    for job in result.jobs:
        if test in job.tests:
            held = job.tests[test]
            groups.setdefault(job.seed, []).append(
                held if keep is None else held[keep[held]]
            )
    return groups


def pooled(result: RunResult, model: str, test: str, n_individuals: int):
    """Per seed, an (individuals, genes) array holding each individual's prediction."""
    out = {}
    for j, job in enumerate(result.jobs):
        if test not in job.tests:
            continue
        shape = (n_individuals, len(result.genes))
        target = out.setdefault(job.seed, np.full(shape, np.nan, dtype=np.float32))
        target[job.tests[test]] = result.pred[(model, j, test)]
    return out
