import numpy as np
import pytest

from expression_shift import vcf

HEADER = b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3\n"


def line(pos, ref, alt, genotypes):
    fields = ["22", str(pos), ".", ref, alt, "100", "PASS", ".", "GT", *genotypes]
    return ("\t".join(fields) + "\n").encode()


LINES = [
    b"##fileformat=VCFv4.1\n",
    HEADER,
    line(1005, "A", "G", ["0|1", "1|1", "0|0"]),
    line(1008, "G", "T", ["0|0", "0|0", "1|0"]),
    line(1010, "AT", "A", ["0|1", "0|0", "0|0"]),
    line(1020, "C", "T,G", ["0|1", "0|2", "0|0"]),
    line(1050, "G", "A", ["0|0", "0|0", "0|1"]),
    line(1060, "T", "C", ["0|0", "0|0", "0|0"]),
    line(5000, "C", "T", ["0|1", "0|1", "0|1"]),
]


@pytest.fixture
def masks():
    cis = vcf.window_mask([1000], 100, 6000)
    seq = vcf.window_mask([1000], 10, 6000)
    return cis, seq


def test_window_mask_marks_positions_within_the_half_width():
    mask = vcf.window_mask([5, 12], 2, 20)
    assert np.flatnonzero(mask).tolist() == [3, 4, 5, 6, 7, 10, 11, 12, 13, 14]


def test_only_biallelic_snps_in_windows_are_kept_with_their_dosages(masks):
    cis, seq = vcf.read_vcf(LINES, ["S1", "S2", "S3"], *masks, min_maf=0.05)
    assert cis.pos.tolist() == [1005, 1008, 1050]
    assert cis.dosage.tolist() == [[1, 2, 0], [0, 0, 1], [0, 0, 1]]
    assert seq.pos.tolist() == [1005, 1008]
    assert seq.ref.tolist() == [0, 2]
    assert seq.alt.tolist() == [2, 3]
    assert seq.haplotype.tolist() == [
        [[0, 1], [1, 1], [0, 0]],
        [[0, 0], [0, 0], [1, 0]],
    ]


def test_min_maf_drops_cis_snps_but_keeps_sequence_snps(masks):
    cis, seq = vcf.read_vcf(LINES, ["S1", "S2", "S3"], *masks, min_maf=0.2)
    assert cis.pos.tolist() == [1005]
    assert seq.pos.tolist() == [1005, 1008]


def test_samples_follow_the_requested_order(masks):
    cis, _ = vcf.read_vcf(LINES, ["S3", "S1"], *masks, min_maf=0.05)
    assert cis.dosage[0].tolist() == [0, 1]


def test_missing_genotype_raises(masks):
    bad = [HEADER, line(1005, "A", "G", ["0|1", ".|.", "0|0"])]
    with pytest.raises(ValueError, match="missing"):
        vcf.read_vcf(bad, ["S1", "S2", "S3"], *masks, min_maf=0.05)
