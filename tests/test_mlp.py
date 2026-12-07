import numpy as np

from expression_shift import folds, mlp


def make_problem(n=150, p=20, seed=0, signal=2.0, noise=0.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p)).astype(np.float32)
    truth = signal * x[:, 3]
    return x, truth + noise * rng.normal(size=n), truth


def test_network_recovers_a_strong_signal_on_new_individuals():
    x, y, truth = make_problem()
    pairs = folds.inner_folds(120, 5, seed=0)
    fit = mlp.mlp_fit(x[:120], y[:120], x[120:], pairs, seed=1)
    assert fit.cv_r2 > 0.5
    assert np.corrcoef(fit.pred, truth[120:])[0, 1] > 0.8


def test_network_finds_little_in_pure_noise():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(150, 20)).astype(np.float32)
    y = rng.normal(size=150)
    fit = mlp.mlp_fit(x[:120], y[:120], x[120:], folds.inner_folds(120, 5, 0), seed=1)
    assert fit.cv_r2 < 0.15


def test_network_falls_back_to_the_mean_without_snps():
    x = np.zeros((40, 0), dtype=np.float32)
    y = np.arange(40, dtype=float)
    fit = mlp.mlp_fit(x, y, x[:5], folds.inner_folds(40, 4, 0), seed=0)
    assert fit.pred.tolist() == [19.5] * 5


def test_same_seed_gives_the_same_predictions():
    x, y, _ = make_problem(n=80, p=10)
    pairs = folds.inner_folds(60, 5, seed=0)
    first = mlp.mlp_fit(x[:60], y[:60], x[60:], pairs, seed=4)
    second = mlp.mlp_fit(x[:60], y[:60], x[60:], pairs, seed=4)
    assert first.pred.tolist() == second.pred.tolist()
