import warnings

import numpy as np
import pytest

from expression_shift import metrics


def test_pearson_by_gene_gives_plus_and_minus_one_on_linear_columns():
    y = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    pred = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
    r = metrics.pearson_by_gene(y, pred, min_n=3)
    assert r == pytest.approx([1.0, -1.0])


def test_pearson_by_gene_ignores_rows_outside_the_mask():
    y = np.array([[1.0], [2.0], [3.0], [100.0]])
    pred = np.array([[1.0], [2.0], [3.0], [0.0]])
    mask = np.array([[True], [True], [True], [False]])
    assert metrics.pearson_by_gene(y, pred, mask, min_n=3)[0] == pytest.approx(1.0)


def test_pearson_by_gene_is_zero_for_a_constant_prediction():
    y = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    pred = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
    r = metrics.pearson_by_gene(y, pred, min_n=3)
    assert r == pytest.approx([0.0, 1.0])


def test_pearson_by_gene_is_nan_for_constant_observations_or_few_rows():
    y = np.array([[4.0, 1.0], [4.0, 2.0], [4.0, 3.0]])
    pred = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    mask = np.array([[True, True], [True, True], [False, False]])
    r = metrics.pearson_by_gene(y, pred, min_n=3)
    assert np.isnan(r[0]) and r[1] == pytest.approx(1.0)
    assert np.isnan(metrics.pearson_by_gene(y, pred, mask, min_n=3)).all()


def test_constant_prediction_by_gene_flags_only_genes_that_can_be_scored():
    y = np.array([[4.0, 1.0, 1.0], [4.0, 2.0, 2.0], [4.0, 3.0, 3.0]])
    pred = np.array([[5.0, 5.0, 1.0], [5.0, 5.0, 2.0], [5.0, 5.0, 3.0]])
    flags = metrics.constant_prediction_by_gene(y, pred, min_n=3)
    assert flags.tolist() == [False, True, False]
    mask = np.array([[True] * 3, [True] * 3, [False] * 3])
    assert not metrics.constant_prediction_by_gene(y, pred, mask, min_n=3).any()


def test_variance_split_matches_hand_calculation():
    y = np.array([[0.0, 10.0], [2.0, 10.0]])
    split = metrics.variance_split(y)
    assert split["between"] == pytest.approx(81.0)
    assert split["within"] == pytest.approx(2.0)
    assert split["between_share"] == pytest.approx(81.0 / 83.0)


def test_gene_mean_prediction_recovers_all_between_and_no_within_variance():
    y = np.array([[0.0, 10.0], [2.0, 10.0], [4.0, 13.0]])
    pred = np.tile(y.mean(axis=0), (3, 1))
    scores = metrics.recovered_variance(y, pred)
    assert scores["r2_between"] == pytest.approx(1.0)
    assert scores["r2_within"] == pytest.approx(0.0)
    assert scores["across_gene_r"] == pytest.approx(1.0)


def test_perfect_prediction_gives_one_on_both_parts():
    y = np.array([[0.0, 10.0], [2.0, 11.0], [4.0, 13.0]])
    scores = metrics.recovered_variance(y, y)
    assert scores["r2_between"] == pytest.approx(1.0)
    assert scores["r2_within"] == pytest.approx(1.0)


def test_within_r2_by_gene_uses_each_genes_own_means():
    y = np.array([[0.0], [2.0], [4.0]])
    shifted = y + 7.0
    assert metrics.within_r2_by_gene(y, shifted, min_n=3)[0] == pytest.approx(1.0)
    flat = np.full_like(y, 2.0)
    assert metrics.within_r2_by_gene(y, flat, min_n=3)[0] == pytest.approx(0.0)


def test_bootstrap_mean_interval_brackets_the_mean():
    values = np.array([0.0, 1.0, 0.5, np.nan, 0.25])
    mean, low, high = metrics.bootstrap_mean(values, n_boot=500, seed=1)
    assert mean == pytest.approx(0.4375)
    assert low <= mean <= high
    constant = metrics.bootstrap_mean(np.full(20, 0.3), n_boot=100, seed=0)
    assert constant == pytest.approx((0.3, 0.3, 0.3))


def test_bootstrap_mean_of_no_defined_value_is_nan_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = metrics.bootstrap_mean([np.nan, np.nan], n_boot=50)
        empty = metrics.bootstrap_mean([], n_boot=50)
    assert all(np.isnan(result)) and all(np.isnan(empty))


def test_bootstrap_difference_of_identical_inputs_is_zero():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    assert metrics.bootstrap_mean_difference(values, values, n_boot=50) == (0, 0, 0)
