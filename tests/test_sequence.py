import gzip

import numpy as np

from expression_shift import sequence

CODES = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8)


def test_fasta_codes_map_bases_in_either_case_and_other_symbols_to_four(tmp_path):
    path = tmp_path / "seq.fa"
    path.write_text(">chr22\nACgt\nNNAC\n")
    assert sequence.read_fasta_codes(path).tolist() == [0, 1, 2, 3, 4, 4, 0, 1]
    packed = tmp_path / "seq.fa.gz"
    with gzip.open(packed, "wt") as handle:
        handle.write(">chr22\nACgt\nNNAC\n")
    assert sequence.read_fasta_codes(packed).tolist() == [0, 1, 2, 3, 4, 4, 0, 1]


def test_window_covers_the_positions_around_the_centre():
    assert sequence.window_codes(CODES, 4, 4, 1).tolist() == [1, 2, 3, 0]


def test_window_is_padded_with_four_beyond_the_sequence_ends():
    assert sequence.window_codes(CODES, 1, 4, 1).tolist() == [4, 4, 0, 1]
    assert sequence.window_codes(CODES, 8, 4, 1).tolist() == [1, 2, 3, 4]


def test_minus_strand_window_is_the_reverse_complement():
    assert sequence.window_codes(CODES, 4, 4, -1).tolist() == [3, 0, 1, 2]


def test_window_edits_keep_snps_inside_and_flip_them_on_the_minus_strand():
    pos = np.array([10, 12, 15, 30])
    alt = np.array([2, 3, 0, 1])
    index, offset, allele = sequence.window_edits(pos, alt, 12, 8, 1)
    assert index.tolist() == [0, 1, 2]
    assert offset.tolist() == [2, 4, 7]
    assert allele.tolist() == [2, 3, 0]
    index, offset, allele = sequence.window_edits(pos, alt, 12, 8, -1)
    assert index.tolist() == [0, 1, 2]
    assert offset.tolist() == [5, 3, 0]
    assert allele.tolist() == [1, 0, 3]
