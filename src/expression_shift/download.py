"""Source files of the study with their expected sizes and checksums."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

EBI = "https://ftp.ebi.ac.uk/pub/databases/microarray/data/experiment/GEUV/E-GEUV-1"
G1000 = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502"
UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19"


@dataclass(frozen=True)
class Source:
    """A remote file with the size and md5 it must have after download."""

    name: str
    url: str
    size: int
    md5: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[1]


# Only the chr22.fa.gz checksum comes from the publisher (md5sum.txt of the hg19
# chromosomes folder). The others were recorded from the first verified download.
SOURCES = (
    Source(
        "expression",
        f"{EBI}/analysis_results/GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz",
        90812592,
        "500bffeed8e0f770c157e0189e9e50ae",
    ),
    Source(
        "panel",
        f"{G1000}/integrated_call_samples_v3.20130502.ALL.panel",
        55156,
        "7ee5675553088230530a7fe88c22f201",
    ),
    Source(
        "genotypes",
        f"{G1000}/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b."
        "20130502.genotypes.vcf.gz",
        205612353,
        "afdf383a32fcef939ca8a468bef23759",
    ),
    Source(
        "reference",
        f"{UCSC}/chromosomes/chr22.fa.gz",
        11327826,
        "2baab477ebcc5a0f4163608ec93e4744",
    ),
    Source(
        "refgene",
        f"{UCSC}/database/refGene.txt.gz",
        8043766,
        "fda2826bdd878cd3cd2ddb515125975d",
    ),
)


def md5_of(path: Path) -> str:
    """Hex md5 of a file, read in blocks."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def problems(path: Path, source: Source) -> list[str]:
    """Reasons the file at path is not the expected one, empty when it is."""
    if not path.exists():
        return ["missing"]
    found = path.stat().st_size
    if found != source.size:
        return [f"size {found}, expected {source.size}"]
    digest = md5_of(path)
    if digest != source.md5:
        return [f"md5 {digest}, expected {source.md5}"]
    return []


def fetch(source: Source, directory: Path, curl_args=()) -> Path:
    """Download one source with curl (resuming a partial file) and verify it."""
    destination = Path(directory) / source.filename
    if problems(destination, source):
        if destination.exists() and destination.stat().st_size >= source.size:
            destination.unlink()
        command = ["curl", "-fL", "--retry", "3", "-C", "-", *curl_args]
        subprocess.run([*command, "-o", str(destination), source.url], check=True)
    found = problems(destination, source)
    if found:
        raise RuntimeError(f"{destination.name}: {found[0]}")
    return destination
