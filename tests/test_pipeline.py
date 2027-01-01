import numpy as np
import pytest

from expression_shift import experiments, metrics, pipeline

LABELS = np.array(["EUR"] * 80 + ["AFR"] * 40)


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    n, n_genes, p = len(LABELS), 4, 25
    dosage = rng.binomial(2, 0.4, size=(n_genes * p, n)).astype(np.int8)
    lo = np.arange(n_genes) * p
    y = np.empty((n, n_genes))
    for g in range(n_genes):
        effect = 1.5 * dosage[lo[g] + 3] if g < 2 else 0.0
        y[:, g] = 5.0 + g + effect + 0.5 * rng.normal(size=n)
    np.savez(tmp_path / "dataset.npz", y=y.astype(np.float32), cis_lo=lo, cis_hi=lo + p)
    np.save(tmp_path / "cis_dosage.npy", dosage)
    return tmp_path / "dataset.npz", tmp_path / "cis_dosage.npy", y


def test_cv_jobs_hold_out_every_individual_once_per_seed():
    jobs = experiments.cv_jobs(LABELS, seeds=[0, 1], n_folds=5)
    assert len(jobs) == 10
    for seed in (0, 1):
        held = np.concatenate([j.tests["heldout"] for j in jobs if j.seed == seed])
        assert sorted(held.tolist()) == list(range(len(LABELS)))
    for job in jobs:
        assert not set(job.train.tolist()) & set(job.tests["heldout"].tolist())


def test_train_size_limits_training_rows_but_keeps_the_same_test_folds():
    full = experiments.cv_jobs(LABELS, seeds=[0])
    small = experiments.cv_jobs(LABELS, seeds=[0], train_size=30)
    for a, b in zip(full, small, strict=True):
        assert len(b.train) == 30
        assert set(b.train.tolist()) <= set(a.train.tolist())
        assert a.tests["heldout"].tolist() == b.tests["heldout"].tolist()


def test_shuffle_uses_one_permutation_per_seed():
    jobs = experiments.cv_jobs(LABELS, seeds=[0, 1], shuffle=True)
    first = [j.genotype_rows for j in jobs if j.seed == 0]
    assert all(rows is first[0] for rows in first)
    assert sorted(first[0].tolist()) == list(range(len(LABELS)))
    assert (
        first[0].tolist() != [j.genotype_rows for j in jobs if j.seed == 1][0].tolist()
    )


def test_ancestry_jobs_train_on_european_and_test_on_african():
    jobs = experiments.ancestry_jobs(LABELS, seeds=[0], n_folds=4)
    assert len(jobs) == 5
    african = set(np.flatnonzero(LABELS == "AFR").tolist())
    for job in jobs[:-1]:
        assert not set(job.train.tolist()) & african
        assert not set(job.tests["eur"].tolist()) & african
    assert jobs[-1].train.tolist() == list(range(80))
    assert set(jobs[-1].tests["afr"].tolist()) == african


def test_gene_mean_model_predicts_the_training_mean(dataset):
    dataset_path, dosage_path, y = dataset
    jobs = experiments.cv_jobs(LABELS, seeds=[0], n_folds=3)
    result = pipeline.run(dataset_path, dosage_path, jobs, ("mean",))
    for j, job in enumerate(jobs):
        expected = y[job.train].mean(axis=0)
        predicted = result.pred[("mean", j, "heldout")]
        assert predicted == pytest.approx(
            np.tile(expected, (len(predicted), 1)), abs=1e-5
        )


def test_ridge_and_elastic_net_predict_genes_with_a_cis_effect(dataset):
    dataset_path, dosage_path, y = dataset
    jobs = experiments.cv_jobs(LABELS, seeds=[0], n_folds=3)
    result = pipeline.run(dataset_path, dosage_path, jobs, ("ridge", "enet"))
    for model in ("ridge", "enet"):
        pred = pipeline.pooled(result, model, "heldout", len(LABELS))[0]
        assert not np.isnan(pred).any()
        r = metrics.pearson_by_gene(y, pred)
        assert (r[:2] > 0.8).all()


def test_shuffled_genotype_rows_remove_the_signal(dataset):
    dataset_path, dosage_path, y = dataset
    jobs = experiments.cv_jobs(LABELS, seeds=[0], n_folds=3, shuffle=True)
    result = pipeline.run(dataset_path, dosage_path, jobs, ("ridge",))
    pred = pipeline.pooled(result, "ridge", "heldout", len(LABELS))[0]
    assert metrics.pearson_by_gene(y, pred)[:2].max() < 0.5


def raising_fitter(x_train, y_train, x_test, pairs, seed):
    raise ValueError("input contains nan")


def test_a_failing_fit_falls_back_to_the_gene_mean_and_is_recorded(dataset):
    dataset_path, dosage_path, y = dataset
    jobs = experiments.cv_jobs(LABELS, seeds=[0], n_folds=3)
    result = pipeline.run(
        dataset_path,
        dosage_path,
        jobs,
        ("bad",),
        genes=[0, 1],
        extra_fitters={"bad": raising_fitter},
    )
    assert len(result.failures) == 6
    assert result.failures[0][2] == "bad"
    expected = y[jobs[0].train, 0].mean()
    assert result.pred[("bad", 0, "heldout")][:, 0] == pytest.approx(expected, abs=1e-5)


def test_fold_groups_list_each_folds_rows_per_seed_and_keep_limits_them():
    none = np.array([], dtype=int)
    jobs = [
        pipeline.Job("a", none, {"eur": np.array([0, 1, 5])}, 0),
        pipeline.Job("b", none, {"eur": np.array([2, 3, 6])}, 0),
        pipeline.Job("c", none, {"afr": np.array([4, 7])}, 0),
        pipeline.Job("d", none, {"eur": np.array([0, 2, 5])}, 1),
    ]
    result = pipeline.RunResult(jobs, ("mean",), np.arange(1), {}, {}, {})
    groups = pipeline.fold_groups(result, "eur")
    listed = {seed: [g.tolist() for g in rows] for seed, rows in groups.items()}
    assert listed == {0: [[0, 1, 5], [2, 3, 6]], 1: [[0, 2, 5]]}
    keep = np.arange(8) < 4
    limited = pipeline.fold_groups(result, "eur", keep)
    listed = {seed: [g.tolist() for g in rows] for seed, rows in limited.items()}
    assert listed == {0: [[0, 1], [2, 3]], 1: [[0, 2]]}


def test_worker_processes_give_the_same_predictions_as_one_process(dataset):
    dataset_path, dosage_path, _ = dataset
    jobs = experiments.cv_jobs(LABELS, seeds=[0], n_folds=2)
    single = pipeline.run(dataset_path, dosage_path, jobs, ("ridge",), genes=[0, 3])
    pool = pipeline.run(
        dataset_path, dosage_path, jobs, ("ridge",), genes=[0, 3], workers=2
    )
    for key, value in single.pred.items():
        assert pool.pred[key].tolist() == value.tolist()
