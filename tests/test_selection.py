import warnings

import numpy as np
import pytest

from expression_shift import pipeline, selection, summarize


def make_result(cv_r2_by_job, tests, seeds):
    jobs = [
        pipeline.Job(f"j{j}", np.array([], dtype=int), {"heldout": rows}, seed)
        for j, (rows, seed) in enumerate(zip(tests, seeds, strict=True))
    ]
    cv = {("enet", j): np.asarray(v) for j, v in enumerate(cv_r2_by_job)}
    return pipeline.RunResult(jobs, ("enet",), np.arange(3), {}, cv, {})


def test_threshold_is_the_pooled_quantile_of_the_null_values():
    null = [np.arange(0, 50), np.arange(50, 101)]
    assert selection.threshold_from_null(null, 0.95) == pytest.approx(95.0)


def test_a_gene_is_kept_only_when_selected_in_at_least_min_folds_folds():
    tests = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    cv = [[0.2, 0.2, 0.0], [0.2, 0.2, 0.0], [0.2, 0.0, 0.0]]
    result = make_result(cv, tests, seeds=[0, 0, 0])
    masks, kept = selection.selection_masks(result, "enet", 0.1, 6, min_folds=3)
    assert kept[0].tolist() == [True, False, False]
    assert masks[0][:, 0].tolist() == [True] * 6
    assert not masks[0][:, 1:].any()


def test_only_folds_that_selected_the_gene_contribute_held_out_rows():
    tests = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    cv = [[0.2, 0.2, 0.0], [0.0, 0.2, 0.0], [0.2, 0.2, 0.0]]
    result = make_result(cv, tests, seeds=[0, 0, 0])
    masks, kept = selection.selection_masks(result, "enet", 0.1, 6, min_folds=2)
    assert kept[0].tolist() == [True, True, False]
    assert masks[0][:, 0].tolist() == [True, True, False, False, True, True]
    assert masks[0][:, 1].tolist() == [True] * 6


def test_seeds_are_selected_separately():
    tests = [np.array([0, 1]), np.array([2, 3])]
    cv = [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0]]
    result = make_result(cv, tests, seeds=[0, 1])
    masks, kept = selection.selection_masks(result, "enet", 0.1, 4, min_folds=1)
    assert kept[0].tolist() == [True, False, False]
    assert kept[1].tolist() == [False, True, False]
    assert masks[1][:, 1].tolist() == [False, False, True, True]


def test_leave_one_seed_out_share_is_near_the_level_for_exchangeable_nulls():
    rng = np.random.default_rng(0)
    null = {seed: rng.normal(size=4000) for seed in range(3)}
    shares = selection.leave_one_seed_out(null, 0.95)
    assert all(0.03 < share < 0.07 for share in shares.values())


def test_r2_against_mean_is_zero_for_the_mean_and_one_for_perfect_predictions():
    y = np.array([[1.0], [2.0], [3.0], [6.0]])
    mean_pred = np.full_like(y, 3.0)
    assert summarize.r2_against_mean(y, mean_pred, mean_pred)[0] == pytest.approx(0.0)
    assert summarize.r2_against_mean(y, y, mean_pred)[0] == pytest.approx(1.0)


def test_model_scores_report_correlation_counts_and_variance_parts():
    rng = np.random.default_rng(1)
    n, genes = 200, 30
    signal = rng.normal(size=(n, genes))
    y = 3.0 + np.arange(genes) + signal
    preds = {0: y.copy(), 1: y + 0.0}
    mean_preds = {s: np.tile(y.mean(axis=0), (n, 1)) for s in preds}
    summary, arrays = summarize.model_scores(y, preds, mean_preds=mean_preds, n_boot=50)
    assert summary["mean_r"] == pytest.approx(1.0)
    assert summary["genes_at_least_threshold_by_seed"] == [30, 30]
    assert summary["r2_within_by_seed"] == pytest.approx([1.0, 1.0])
    assert summary["r2_vs_gene_mean"] == pytest.approx(1.0)
    assert arrays["r"].shape == (genes,)
    rows = np.arange(n) < 100
    restricted, _ = summarize.model_scores(y, preds, rows=rows, n_boot=50)
    assert restricted["n_individuals"] == 100


def test_null_quantiles_of_no_defined_value_are_nan_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quantiles = summarize.null_quantiles(np.array([np.nan, np.nan]))
    assert set(quantiles) == {"sd", "p95", "p99"}
    assert all(np.isnan(v) for v in quantiles.values())


def test_null_quantiles_of_a_constant_sequence():
    quantiles = summarize.null_quantiles(np.array([0.1, 0.1, np.nan]))
    assert quantiles == {
        "sd": 0.0,
        "p95": pytest.approx(0.1),
        "p99": pytest.approx(0.1),
    }
