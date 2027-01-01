import json
import warnings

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


def test_groups_are_scored_one_at_a_time_so_a_fold_offset_does_not_pool():
    y = table(20)
    pred = y.copy()
    pred[10:] += 50.0
    folds = {0: [np.arange(10), np.arange(10, 20)]}
    pooled, _ = summarize.model_scores(y, {0: pred}, n_boot=50)
    single, _ = summarize.model_scores(y, {0: pred}, groups=folds, n_boot=50)
    assert pooled["mean_r"] < 0.5
    assert single["mean_r"] == pytest.approx(1.0)
    assert single["n_individuals"] == 20
    assert single["group_sizes"] == [10, 10]
    assert "group_sizes" not in pooled


def test_a_gene_constant_in_one_group_is_averaged_with_its_other_groups():
    y = table(20)
    pred = y.copy()
    pred[:10, 2:] = y[:10, 2:].mean(axis=0)
    folds = {0: [np.arange(10), np.arange(10, 20)]}
    summary, arrays = summarize.model_scores(y, {0: pred}, groups=folds, n_boot=50)
    assert arrays["r"].tolist() == pytest.approx([1.0, 1.0, 0.5, 0.5])
    assert summary["mean_r"] == pytest.approx((1 + 1 + 0.5 + 0.5) / 4)
    assert summary["n_constant_by_seed"] == pytest.approx([(2 + 0) / 2])
    assert summary["genes_at_least_threshold_by_seed"] == pytest.approx([(2 + 4) / 2])


def test_group_scores_use_each_groups_own_gene_mean_baseline():
    y = table(20)
    first, second = y[:10].mean(axis=0), y[10:].mean(axis=0)
    baseline = np.vstack([np.tile(first, (10, 1)), np.tile(second, (10, 1))])
    folds = {0: [np.arange(10), np.arange(10, 20)]}
    summary, _ = summarize.model_scores(
        y, {0: y.copy()}, mean_preds={0: baseline}, groups=folds, n_boot=50
    )
    assert summary["r2_vs_gene_mean"] == pytest.approx(1.0)
    assert summary["r2_within_by_seed"] == pytest.approx([1.0])


def test_to_json_writes_null_for_nan_and_infinity():
    content = {
        "a": float("nan"),
        "b": [1.0, float("inf")],
        "c": {"d": np.float64("nan"), "e": 2},
    }
    text = summarize.to_json(content)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"a": None, "b": [1.0, None], "c": {"d": None, "e": 2}}


def test_scoring_no_rows_gives_undefined_scores_and_no_warning():
    y = table()
    none = np.zeros(len(y), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary, _ = summarize.model_scores(
            y, {0: y.copy()}, rows=none, mean_preds={0: y.copy()}, n_boot=50
        )
    assert summary["n_genes_scored"] == 0
    assert summary["n_individuals"] == 0
    assert np.isnan(summary["mean_r"]) and np.isnan(summary["mean_r_by_seed"][0])
    assert np.isnan(summary["r2_vs_gene_mean"])
    assert np.isnan(summary["share_genes_better_than_mean"])
    assert json.loads(summarize.to_json(summary))["mean_r"] is None


def test_r2_against_the_mean_is_undefined_where_the_baseline_has_no_error():
    y = np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    baseline = np.tile(y.mean(axis=0), (3, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r2 = summarize.r2_against_mean(y, y + 0.1, baseline)
    assert np.isnan(r2[0])
    assert r2[1] == pytest.approx(1 - 0.03 / 2)
