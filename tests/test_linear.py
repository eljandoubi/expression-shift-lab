import numpy as np
import pytest
from sklearn.linear_model import Ridge

from expression_shift import folds, linear


def make_problem(n=150, p=20, seed=0, signal=2.0, noise=0.1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p)).astype(np.float32)
    truth = signal * x[:, 3]
    y = truth + noise * rng.normal(size=n)
    return x, y, truth


def test_standardise_drops_rare_snps_and_scales_with_training_statistics():
    train = np.array([[0, 0], [1, 0], [2, 0], [1, 1]], dtype=np.float32)
    test = np.array([[2, 1]], dtype=np.float32)
    scaled_train, scaled_test = linear.standardise(train, test, min_maf=0.2)
    assert scaled_train.shape == (4, 1)
    assert scaled_train.mean() == pytest.approx(0.0, abs=1e-6)
    assert scaled_train.std() == pytest.approx(1.0, abs=1e-6)
    assert scaled_test[0, 0] == pytest.approx(1 / np.sqrt(0.5), rel=1e-5)


def test_standardise_drops_snps_that_are_constant_in_the_training_rows():
    train = np.array([[1, 0], [1, 1], [1, 2], [1, 1]], dtype=np.float32)
    test = np.array([[1, 2]], dtype=np.float32)
    scaled_train, scaled_test = linear.standardise(train, test, min_maf=0.05)
    assert scaled_train.shape == (4, 1) and scaled_test.shape == (1, 1)
    assert np.isfinite(scaled_train).all() and np.isfinite(scaled_test).all()


def test_mean_fit_predicts_the_training_mean():
    fit = linear.mean_fit(np.array([1.0, 2.0, 3.0]), 4)
    assert fit.pred.tolist() == [2.0, 2.0, 2.0, 2.0]
    assert fit.cv_r2 == 0.0


def test_dual_ridge_matches_the_primal_solution_from_scikit_learn():
    x, y, _ = make_problem(n=30, p=10, seed=1)
    x_new = np.random.default_rng(5).normal(size=(5, 10))
    x64 = x.astype(np.float64)
    expected = Ridge(alpha=3.0).fit(x64, y).predict(x_new)
    pred = linear._dual_predict(x64 @ x64.T, x_new @ x64.T, y, np.array([3.0]))
    assert pred[:, 0] == pytest.approx(expected, abs=1e-8)


def test_ridge_recovers_a_strong_signal_on_new_individuals():
    x, y, truth = make_problem()
    pairs = folds.inner_folds(120, 5, seed=0)
    fit = linear.ridge_fit(x[:120], y[:120], x[120:], pairs)
    assert fit.cv_r2 > 0.9
    assert np.corrcoef(fit.pred, truth[120:])[0, 1] > 0.95


def test_ridge_finds_nothing_in_pure_noise():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(150, 20)).astype(np.float32)
    y = rng.normal(size=150)
    fit = linear.ridge_fit(x[:120], y[:120], x[120:], folds.inner_folds(120, 5, 0))
    assert fit.cv_r2 < 0.05


def test_elastic_net_recovers_a_sparse_signal_with_few_nonzero_weights():
    x, y, truth = make_problem()
    pairs = folds.inner_folds(120, 5, seed=0)
    fit = linear.enet_fit(x[:120], y[:120], x[120:], pairs)
    assert fit.cv_r2 > 0.9
    assert 1 <= fit.size <= 10
    assert np.corrcoef(fit.pred, truth[120:])[0, 1] > 0.95


def test_models_fall_back_to_the_mean_without_snps():
    x = np.zeros((40, 0), dtype=np.float32)
    y = np.arange(40, dtype=float)
    pairs = folds.inner_folds(40, 4, seed=0)
    for fit in (
        linear.ridge_fit(x, y, x[:5], pairs),
        linear.enet_fit(x, y, x[:5], pairs),
    ):
        assert fit.pred.tolist() == [19.5] * 5
        assert fit.size == 0
