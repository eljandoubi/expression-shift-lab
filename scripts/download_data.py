"""Download the source files into a folder and check their sizes and checksums."""

import argparse
from pathlib import Path

from expression_shift.download import SOURCES, fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--noproxy", action="store_true", help="pass --noproxy '*' to curl"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    extra = ["--noproxy", "*"] if args.noproxy else []
    for source in SOURCES:
        path = fetch(source, args.out, extra)
        print(f"ok {source.size:>10} bytes  {path}")


if __name__ == "__main__":
    main()
