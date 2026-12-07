import gzip

import numpy as np
import pytest

from expression_shift import prepare


def write_gz(path, text):
    with gzip.open(path, "wt") as handle:
        handle.write(text)
    return path


@pytest.fixture
def sources(tmp_path):
    panel = tmp_path / "panel.txt"
    panel.write_text(
        "sample\tpop\tsuper_pop\tgender\t\t\n"
        "A1\tGBR\tEUR\tmale\nA2\tGBR\tEUR\tfemale\nB1\tYRI\tAFR\tmale\n"
    )
    expression = write_gz(
        tmp_path / "expr.txt.gz",
        "TargetID\tGene_Symbol\tChr\tCoord\tA1\tA2\tB1\tX9\n"
        "G1\tG1\t22\t1000\t1.0\t2.0\t3.0\t9.0\n"
        "G2\tG2\t22\t5000\t4.0\t5.0\t7.0\t9.0\n"
        "G3\tG3\t22\t9000\t1.0\t1.0\t2.0\t1.0\n"
        "G4\tG4\t1\t100\t1.0\t1.0\t1.0\t1.0\n",
    )
    refgene_rows = [
        ["0", "N1", "chr22", "+", "999", "3000", "0", "0", "1", "", "", "0", "A"],
        ["0", "N2", "chr22", "-", "4000", "5010", "0", "0", "1", "", "", "0", "B"],
    ]
    refgene = write_gz(
        tmp_path / "refGene.txt.gz",
        "\n".join("\t".join(row) for row in refgene_rows) + "\n",
    )

    def vcf_line(pos, ref, alt, genotypes):
        fields = ["22", str(pos), ".", ref, alt, "100", "PASS", ".", "GT", *genotypes]
        return "\t".join(fields) + "\n"

    genotypes = write_gz(
        tmp_path / "geno.vcf.gz",
        "##fileformat=VCFv4.1\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tB1\tA2\tA1\n"
        + vcf_line(960, "A", "G", ["1|1", "0|0", "0|1"])
        + vcf_line(1004, "C", "T", ["0|0", "1|0", "0|0"])
        + vcf_line(5000, "G", "A", ["0|0", "0|1", "0|1"])
        + vcf_line(5012, "A", "C", ["0|0", "0|0", "1|1"])
        + vcf_line(20000, "A", "C", ["0|1", "0|1", "0|1"]),
    )
    reference = tmp_path / "chr22.fa"
    reference.write_text(">chr22\n" + "ACGT" * 1500 + "\n")
    return {
        "panel": panel,
        "expression": expression,
        "refgene": refgene,
        "genotypes": genotypes,
        "reference": reference,
    }


def test_build_keeps_genes_with_a_start_and_individuals_with_genotypes(
    sources, tmp_path
):
    summary = prepare.build(
        sources, tmp_path / "out", cis_half_width=50, seq_length=16, min_maf=0.01
    )
    assert summary["expression_rows_on_chromosome"] == 3
    assert summary["genes_kept"] == 2
    assert summary["samples_missing_from_panel"] == ["X9"]
    assert summary["individuals_by_super_population"] == {"AFR": 1, "EUR": 2}
    assert summary["stored_cis_snps"] == 4
    assert summary["stored_sequence_snps"] == 2


def test_build_orders_samples_as_in_the_expression_file(sources, tmp_path):
    prepare.build(sources, tmp_path / "out", cis_half_width=50, seq_length=16)
    cis_dosage = np.load(tmp_path / "out" / "cis_dosage.npy")
    assert cis_dosage.tolist() == [[1, 0, 2], [0, 1, 0], [1, 1, 0], [2, 0, 0]]
    arrays = np.load(tmp_path / "out" / "dataset.npz")
    assert arrays["sample_ids"].tolist() == ["A1", "A2", "B1"]


def test_build_gives_each_gene_its_cis_slice_and_oriented_window(sources, tmp_path):
    prepare.build(sources, tmp_path / "out", cis_half_width=50, seq_length=16)
    arrays = np.load(tmp_path / "out" / "dataset.npz")
    assert arrays["tss"].tolist() == [1000, 5010]
    assert arrays["strand"].tolist() == [1, -1]
    assert arrays["cis_lo"].tolist() == [0, 2]
    assert arrays["cis_hi"].tolist() == [2, 4]
    assert arrays["windows"][0].tolist() == [3, 0, 1, 2] * 4
    assert arrays["windows"][1].tolist() == [3, 0, 1, 2] * 4
    assert arrays["y"].shape == (3, 2)


def test_build_maps_window_snps_into_the_gene_frame(sources, tmp_path):
    prepare.build(sources, tmp_path / "out", cis_half_width=50, seq_length=16)
    arrays = np.load(tmp_path / "out" / "dataset.npz")
    assert arrays["edit_pointer"].tolist() == [0, 1, 2]
    assert arrays["edit_snp"].tolist() == [0, 1]
    assert arrays["edit_offset"].tolist() == [12, 5]
    assert arrays["edit_alt"].tolist() == [3, 2]
    haplotype = np.load(tmp_path / "out" / "seq_haplotype.npy")
    assert haplotype[1, 0].tolist() == [1, 1]
