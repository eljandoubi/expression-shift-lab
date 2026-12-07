"""Reference sequence windows and haplotype edits for the sequence model."""

from __future__ import annotations

import gzip

import numpy as np

CODE_TABLE = np.full(256, 4, dtype=np.uint8)
for _code, _letters in enumerate(("Aa", "Cc", "Gg", "Tt")):
    for _letter in _letters:
        CODE_TABLE[ord(_letter)] = _code


def read_fasta_codes(path) -> np.ndarray:
    """Codes of a single-sequence FASTA: A, C, G, T as 0 to 3 and anything else as 4."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        lines = [line.strip() for line in handle if not line.startswith(b">")]
    return CODE_TABLE[np.frombuffer(b"".join(lines), dtype=np.uint8)]


def window_codes(codes, centre: int, length: int, strand: int) -> np.ndarray:
    """Reference codes around a 1-based centre, reverse complemented for strand -1."""
    start = centre - length // 2
    window = np.full(length, 4, dtype=np.int16)
    first, last = max(start, 1), min(start + length, len(codes) + 1)
    window[first - start : last - start] = codes[first - 1 : last - 1]
    if strand < 0:
        window = np.where(window < 4, 3 - window, 4)[::-1]
    return window.astype(np.uint8)


def window_edits(pos, alt, centre: int, length: int, strand: int):
    """SNPs inside the same window: indices, offsets and alt codes in its frame."""
    offset = np.asarray(pos) - (centre - length // 2)
    inside = (offset >= 0) & (offset < length)
    offset, alt = offset[inside], np.asarray(alt)[inside]
    if strand < 0:
        offset, alt = length - 1 - offset, 3 - alt
    return np.flatnonzero(inside), offset, alt
