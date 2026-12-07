import numpy as np
import pytest
import torch

from expression_shift import cnn


@pytest.fixture
def tiny():
    windows = np.array([[0, 1, 2, 3, 0, 1, 2, 3], [3] * 8], dtype=np.uint8)
    empty = np.array([], dtype=int)
    edits = [(np.array([0]), np.array([3]), np.array([2])), (empty, empty, empty)]
    haplotype = np.array([[[1, 0], [0, 0], [1, 1]]], dtype=np.int8)
    return cnn.WindowData(windows, edits, haplotype)


def test_alt_alleles_are_applied_on_the_haplotypes_that_carry_them(tiny):
    codes = cnn.batch_codes(tiny, np.array([0, 1, 2]), np.array([0, 0, 0]))
    reference = [0, 1, 2, 3, 0, 1, 2, 3]
    changed = [0, 1, 2, 2, 0, 1, 2, 3]
    assert codes[0, 0].tolist() == changed and codes[0, 1].tolist() == reference
    assert codes[1, 0].tolist() == reference and codes[1, 1].tolist() == reference
    assert codes[2, 0].tolist() == changed and codes[2, 1].tolist() == changed


def test_genes_without_edits_keep_their_reference_window(tiny):
    codes = cnn.batch_codes(tiny, np.array([0]), np.array([1]))
    assert codes[0, 0].tolist() == [3] * 8 and codes[0, 1].tolist() == [3] * 8


def test_genotype_rows_make_an_individual_use_another_individuals_haplotypes(tiny):
    codes = cnn.batch_codes(
        tiny, np.array([0]), np.array([0]), genotype_rows=np.array([2, 1, 0])
    )
    assert codes[0, 0].tolist() == [0, 1, 2, 2, 0, 1, 2, 3]
    assert codes[0, 1].tolist() == [0, 1, 2, 2, 0, 1, 2, 3]


def test_one_hot_gives_zero_vectors_for_unknown_bases():
    hot = cnn.one_hot(np.array([[[0, 4], [1, 2]]]))
    assert hot.shape == (2, 4, 2)
    assert hot[0, :, 0].tolist() == [1, 0, 0, 0]
    assert hot[0, :, 1].tolist() == [0, 0, 0, 0]
    assert hot[1, :, 0].tolist() == [0, 1, 0, 0]
    assert hot[1, :, 1].tolist() == [0, 0, 1, 0]


def test_crop_keeps_the_central_window_and_shifts_the_edits():
    dataset = {
        "windows": np.arange(16, dtype=np.uint8).reshape(1, 16) % 4,
        "edit_pointer": np.array([0, 2]),
        "edit_snp": np.array([0, 1]),
        "edit_offset": np.array([2, 9]),
        "edit_alt": np.array([1, 2]),
    }
    data = cnn.load_window_data(dataset, np.zeros((2, 1, 2), dtype=np.int8), length=8)
    assert data.windows.tolist() == [[0, 1, 2, 3, 0, 1, 2, 3]]
    snp, offset, alt = data.edits[0]
    assert snp.tolist() == [1] and offset.tolist() == [5] and alt.tolist() == [2]


def test_parameter_count_matches_the_layer_sizes():
    conv = (4 * 16 * 11 + 16) + (16 * 32 * 7 + 32) + (32 * 32 * 5 + 32)
    dense = (256 * 32 + 32) + (32 + 1)
    assert cnn.count_parameters(cnn.SequenceNet()) == conv + dense == 17745


def test_network_gives_one_value_per_individual_and_gene_cell():
    hot = torch.zeros(6, 4, 64)
    assert cnn.SequenceNet()(hot).shape == (3,)


def test_training_on_distinct_windows_recovers_the_gene_means():
    rng = np.random.default_rng(0)
    n_genes, n_ind, length = 6, 40, 64
    windows = rng.integers(0, 4, size=(n_genes, length)).astype(np.uint8)
    empty = np.array([], dtype=int)
    data = cnn.WindowData(
        windows, [(empty, empty, empty)] * n_genes, np.zeros((1, n_ind, 2), np.int8)
    )
    means = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    y = means + 0.1 * rng.normal(size=(n_ind, n_genes))
    train, test = np.arange(30), np.arange(30, 40)
    pred, n_params = cnn.train_predict(
        data, y, train, test, seed=0, steps=300, batch=64
    )
    assert pred.shape == (10, n_genes)
    assert n_params == 17745
    assert np.corrcoef(pred.mean(axis=0), means)[0, 1] > 0.8
