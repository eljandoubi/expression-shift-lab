"""Reader for the phased genotype VCF: cis dosages and haplotypes near gene starts."""

from __future__ import annotations

from dataclasses import dataclass
from operator import itemgetter

import numpy as np

BASE_CODES = {b"A": 0, b"C": 1, b"G": 2, b"T": 3}


@dataclass
class CisSnps:
    """Alternate allele dosages (SNPs by samples) at the given positions."""

    pos: np.ndarray
    dosage: np.ndarray


@dataclass
class SeqSnps:
    """Allele codes and phased haplotypes (SNPs by samples by 2) of window SNPs."""

    pos: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    haplotype: np.ndarray


def window_mask(centres, half_width: int, length: int) -> np.ndarray:
    """Boolean array over positions, True within half_width of any centre."""
    mask = np.zeros(length, dtype=bool)
    for centre in centres:
        mask[max(centre - half_width, 0) : centre + half_width + 1] = True
    return mask


def _sample_getter(header: bytes, samples):
    names = header.rstrip(b"\n").split(b"\t")[9:]
    index = {name.decode(): i for i, name in enumerate(names)}
    columns = [index[s] for s in samples]
    if len(columns) == 1:
        return lambda fields: (fields[columns[0]],)
    return itemgetter(*columns)


def read_vcf(lines, samples, cis_mask, seq_mask, min_maf: float):
    """Scan VCF lines once for MAF-filtered cis SNPs and variable window SNPs."""
    n = len(samples)
    cis_pos, cis_dosage = [], []
    seq_pos, seq_ref, seq_alt, seq_hap = [], [], [], []
    getter = None
    for line in lines:
        if line.startswith(b"##"):
            continue
        if line.startswith(b"#"):
            getter = _sample_getter(line, samples)
            continue
        if getter is None:
            raise ValueError("data line before the #CHROM header")
        head = line.split(b"\t", 9)
        pos = int(head[1])
        if pos >= len(cis_mask) or not (cis_mask[pos] or seq_mask[pos]):
            continue
        ref, alt = BASE_CODES.get(head[3]), BASE_CODES.get(head[4])
        if ref is None or alt is None:
            continue
        joined = b"".join(getter(head[9].rstrip(b"\n").split(b"\t")))
        if len(joined) != 3 * n:
            raise ValueError(f"unexpected genotype width at position {pos}")
        alleles = np.frombuffer(joined, dtype=np.uint8).reshape(n, 3)
        first = alleles[:, 0].astype(np.int8) - 48
        second = alleles[:, 2].astype(np.int8) - 48
        if min(first.min(), second.min()) < 0 or max(first.max(), second.max()) > 1:
            raise ValueError(f"missing or multi-allelic genotype at position {pos}")
        dosage = first + second
        freq = dosage.sum() / (2 * n)
        if cis_mask[pos] and min(freq, 1 - freq) >= min_maf:
            cis_pos.append(pos)
            cis_dosage.append(dosage)
        if seq_mask[pos] and dosage.any():
            seq_pos.append(pos)
            seq_ref.append(ref)
            seq_alt.append(alt)
            seq_hap.append(np.stack([first, second], axis=1))
    cis = CisSnps(
        pos=np.asarray(cis_pos, dtype=np.int32),
        dosage=np.asarray(cis_dosage, dtype=np.int8).reshape(-1, n),
    )
    seq = SeqSnps(
        pos=np.asarray(seq_pos, dtype=np.int32),
        ref=np.asarray(seq_ref, dtype=np.int8),
        alt=np.asarray(seq_alt, dtype=np.int8),
        haplotype=np.asarray(seq_hap, dtype=np.int8).reshape(-1, n, 2),
    )
    return cis, seq
