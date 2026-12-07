import gzip

import numpy as np
import pytest

from expression_shift import data


@pytest.fixture
def expression_file(tmp_path):
    lines = [
        "TargetID\tGene_Symbol\tChr\tCoord\tA1\tA2\tB1",
        "G1\tG1\t22\t1000\t1.0\t2.0\t3.0",
        "G2\tG2\t1\t5000\t4.0\t5.0\t6.0",
        "G3\tG3\t22\t9000\t-1.5\t0.0\t0.5",
    ]
    path = tmp_path / "expr.txt.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def test_read_expression_keeps_only_the_requested_chromosome(expression_file):
    ids, coords, samples, matrix = data.read_expression(expression_file, "22")
    assert ids == ["G1", "G3"]
    assert coords.tolist() == [1000, 9000]
    assert samples == ["A1", "A2", "B1"]
    assert matrix.tolist() == [[1.0, 2.0, 3.0], [-1.5, 0.0, 0.5]]


def test_read_panel_maps_sample_to_population_pair(tmp_path):
    path = tmp_path / "panel.txt"
    path.write_text(
        "sample\tpop\tsuper_pop\tgender\t\t\nA1\tGBR\tEUR\tmale\nB1\tYRI\tAFR\tfemale\n"
    )
    assert data.read_panel(path) == {"A1": ("GBR", "EUR"), "B1": ("YRI", "AFR")}


def test_align_samples_drops_samples_missing_from_the_panel():
    panel = {"A1": ("GBR", "EUR"), "B1": ("YRI", "AFR")}
    keep, labels = data.align_samples(["A1", "X9", "B1"], panel)
    assert keep.tolist() == [0, 2]
    assert labels.tolist() == ["EUR", "AFR"]


def test_refgene_start_is_txstart_plus_one_on_plus_and_txend_on_minus(tmp_path):
    rows = [
        ["0", "NM_1", "chr22", "+", "999", "5000", "0", "0", "1", "", "", "0", "A"],
        ["0", "NM_2", "chr22", "-", "2000", "7000", "0", "0", "1", "", "", "0", "B"],
        ["0", "NM_3", "chr1", "+", "10", "20", "0", "0", "1", "", "", "0", "C"],
    ]
    path = tmp_path / "refGene.txt"
    path.write_text("\n".join("\t".join(r) for r in rows) + "\n")
    starts, strands = data.read_refgene_starts(path, "chr22")
    assert starts.tolist() == [1000, 7000]
    assert strands.tolist() == [1, -1]


def test_match_starts_picks_nearest_within_distance_and_flags_the_rest():
    starts = np.array([1000, 5000, 9000])
    coords = np.array([1010, 4000, 5100, 20000, 100])
    matched = data.match_starts(coords, starts, max_distance=200)
    assert matched.tolist() == [0, -1, 1, -1, -1]


def test_phenotype_clips_each_gene_to_its_first_and_ninety_ninth_percentile():
    values = np.linspace(0.0, 100.0, 101)[:, None]
    y = data.make_phenotype(values)
    assert y.min() == pytest.approx(np.arcsinh(1.0))
    assert y.max() == pytest.approx(np.arcsinh(99.0))
    assert y.shape == values.shape
