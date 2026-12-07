"""Print the README tables from the JSON files in results/."""

import argparse
from pathlib import Path

from expression_shift import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(report.render(args.results), end="")


if __name__ == "__main__":
    main()
