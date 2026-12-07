"""Build the processed arrays of the study from the downloaded source files."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from expression_shift import data, metrics, sequence, vcf

CIS_HALF_WIDTH = 100_000
SEQ_LENGTH = 2048
MAX_START_DISTANCE = 1_000
MIN_STORED_MAF = 0.01


def _summary_of(counts: dict, arrays: dict) -> dict:
    per_gene = arrays["cis_hi"] - arrays["cis_lo"]
    return {
        **counts,
        "stored_snps_per_gene": {
            "min": int(per_gene.min()),
            "median": float(np.median(per_gene)),
            "max": int(per_gene.max()),
        },
        "start_difference_bp": {
            "median": float(np.median(np.abs(arrays["coord"] - arrays["tss"]))),
            "max": int(np.abs(arrays["coord"] - arrays["tss"]).max()),
        },
        "phenotype_variance_split": metrics.variance_split(arrays["y"]),
    }


def build(
    paths: dict[str, Path],
    out: Path,
    chrom: str = "22",
    cis_half_width: int = CIS_HALF_WIDTH,
    seq_length: int = SEQ_LENGTH,
    max_start_distance: int = MAX_START_DISTANCE,
    min_maf: float = MIN_STORED_MAF,
) -> dict:
    """Write processed arrays to out and return a summary of what was kept."""
    panel = data.read_panel(paths["panel"])
    gene_ids, coords, samples, values = data.read_expression(paths["expression"], chrom)
    keep, super_pop = data.align_samples(samples, panel)
    sample_ids = [samples[i] for i in keep]
    starts, strands = data.read_refgene_starts(paths["refgene"], "chr" + chrom)
    nearest = data.match_starts(coords, starts, max_start_distance)
    genes = np.flatnonzero(nearest >= 0)
    tss, strand = starts[nearest[genes]], strands[nearest[genes]]

    raw = values[genes][:, keep].T
    y = data.make_phenotype(raw)

    length = int(tss.max()) + max(cis_half_width, seq_length // 2) + 2
    cis_mask = vcf.window_mask(tss, cis_half_width, length)
    seq_mask = vcf.window_mask(tss, seq_length // 2, length)
    with gzip.open(paths["genotypes"], "rb") as handle:
        cis, seq = vcf.read_vcf(handle, sample_ids, cis_mask, seq_mask, min_maf)
    cis_lo = np.searchsorted(cis.pos, tss - cis_half_width, side="left")
    cis_hi = np.searchsorted(cis.pos, tss + cis_half_width, side="right")

    codes = sequence.read_fasta_codes(paths["reference"])
    windows = np.stack(
        [
            sequence.window_codes(codes, int(t), seq_length, int(s))
            for t, s in zip(tss, strand, strict=True)
        ]
    )
    edit_snp, edit_offset, edit_alt, pointer = [], [], [], [0]
    for t, s in zip(tss, strand, strict=True):
        index, offset, allele = sequence.window_edits(
            seq.pos, seq.alt, int(t), seq_length, int(s)
        )
        edit_snp.append(index)
        edit_offset.append(offset)
        edit_alt.append(allele)
        pointer.append(pointer[-1] + len(index))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "cis_dosage.npy", cis.dosage)
    np.save(out / "seq_haplotype.npy", seq.haplotype)
    arrays = {
        "gene_ids": np.asarray([gene_ids[i] for i in genes]),
        "coord": coords[genes],
        "tss": tss,
        "strand": strand,
        "y": y.astype(np.float32),
        "sample_ids": np.asarray(sample_ids),
        "super_pop": super_pop,
        "cis_pos": cis.pos,
        "cis_lo": cis_lo,
        "cis_hi": cis_hi,
        "windows": windows,
        "edit_pointer": np.asarray(pointer),
        "edit_snp": np.concatenate(edit_snp),
        "edit_offset": np.concatenate(edit_offset),
        "edit_alt": np.concatenate(edit_alt),
    }
    np.savez(out / "dataset.npz", **arrays)
    counts = {
        "expression_rows_on_chromosome": len(gene_ids),
        "genes_kept": int(len(genes)),
        "genes_without_refgene_start": int(len(gene_ids) - len(genes)),
        "samples_in_expression_file": len(samples),
        "individuals_kept": len(sample_ids),
        "samples_missing_from_panel": [s for s in samples if s not in panel],
        "individuals_by_super_population": {
            str(k): int(v)
            for k, v in zip(*np.unique(super_pop, return_counts=True), strict=True)
        },
        "stored_cis_snps": int(len(cis.pos)),
        "stored_sequence_snps": int(len(seq.pos)),
        "share_of_values_changed_by_clipping": float((y != np.arcsinh(raw)).mean()),
    }
    return _summary_of(counts, arrays)
