"""Turn the downloaded files into processed arrays and a summary of the data."""

import argparse
import json
from pathlib import Path

from expression_shift import download, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--summary", type=Path, default=Path("results/data_summary.json")
    )
    args = parser.parse_args()
    paths = {source.name: args.raw / source.filename for source in download.SOURCES}
    summary = prepare.build(paths, args.out)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(args.summary)


if __name__ == "__main__":
    main()
