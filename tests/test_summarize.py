import numpy as np
import pytest

from expression_shift import summarize


def table(n=12):
    """Observations of four genes on n individuals."""
    rng = np.random.default_rng(3)
    return rng.normal(size=(n, 4)) + np.array([1.0, 2.0, 3.0, 4.0])


def test_a_constant_prediction_counts_as_zero_in_the_mean_over_genes():
    y = table()
    pred = y.copy()
    pred[:, 2:] = y[:, 2:].mean(axis=0)
    summary, arrays = summarize.model_scores(y, {0: pred}, n_boot=50)
    assert arrays["r"].tolist() == pytest.approx([1.0, 1.0, 0.0, 0.0])
    assert summary["mean_r"] == pytest.approx((1 + 1 + 0 + 0) / 4)
    assert summary["n_constant_by_seed"] == [2]
    assert summary["n_genes"] == 4
    assert summary["n_genes_scored"] == 4
    assert summary["genes_at_least_threshold_by_seed"] == [2]


def test_the_mean_over_genes_equals_the_mean_of_the_seed_means():
    y = table()
    first = y.copy()
    first[:, 2:] = y[:, 2:].mean(axis=0)
    second = y.copy()
    second[:, 3] = y[:, 3].mean()
    summary, _ = summarize.model_scores(y, {0: first, 1: second}, n_boot=50)
    assert summary["mean_r_by_seed"] == pytest.approx([0.5, 0.75])
    assert summary["n_constant_by_seed"] == [2, 1]
    assert summary["mean_r"] == pytest.approx((1 + 1 + 0.5 + 0) / 4)
    assert summary["mean_r"] == pytest.approx(np.mean(summary["mean_r_by_seed"]))


def test_a_gene_with_constant_observations_is_left_out_and_not_counted_as_scored():
    y = table()
    y[:, 1] = 7.0
    summary, _ = summarize.model_scores(y, {0: table()}, n_boot=50)
    assert summary["n_genes"] == 4
    assert summary["n_genes_scored"] == 3
    assert summary["n_constant_by_seed"] == [0]
