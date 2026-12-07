import numpy as np

from expression_shift import folds


def test_every_individual_is_in_exactly_one_fold_and_sizes_are_balanced():
    labels = ["A"] * 7 + ["B"] * 3
    assignment = folds.stratified_folds(labels, 5, seed=0)
    assert sorted(set(assignment.tolist())) == [0, 1, 2, 3, 4]
    assert np.bincount(assignment).tolist() == [2, 2, 2, 2, 2]


def test_each_label_is_spread_over_the_folds():
    labels = np.array(["A"] * 100 + ["B"] * 40)
    assignment = folds.stratified_folds(labels, 5, seed=3)
    counts_b = np.bincount(assignment[labels == "B"], minlength=5)
    counts_a = np.bincount(assignment[labels == "A"], minlength=5)
    assert counts_b.tolist() == [8, 8, 8, 8, 8]
    assert counts_a.tolist() == [20, 20, 20, 20, 20]


def test_fold_assignment_depends_on_the_seed_only():
    labels = ["A"] * 30 + ["B"] * 12
    first = folds.stratified_folds(labels, 5, seed=1)
    again = folds.stratified_folds(labels, 5, seed=1)
    other = folds.stratified_folds(labels, 5, seed=2)
    assert first.tolist() == again.tolist()
    assert first.tolist() != other.tolist()


def test_inner_folds_partition_the_indices():
    pairs = folds.inner_folds(11, 4, seed=0)
    assert len(pairs) == 4
    validation = np.concatenate([val for _, val in pairs])
    assert sorted(validation.tolist()) == list(range(11))
    for train, val in pairs:
        assert not set(train.tolist()) & set(val.tolist())
        assert len(train) + len(val) == 11


def test_subsample_returns_sorted_unique_subset_or_everything():
    indices = np.arange(10, 60)
    subset = folds.subsample(indices, 20, seed=5)
    assert len(subset) == 20
    assert len(set(subset.tolist())) == 20
    assert subset.tolist() == sorted(subset.tolist())
    assert set(subset.tolist()) <= set(indices.tolist())
    assert folds.subsample(indices, 100, seed=5).tolist() == indices.tolist()
