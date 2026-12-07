"""Draw the README figures from the files in results/."""

import argparse
import json
from pathlib import Path

from expression_shift import figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = args.results
    per_gene = figures.read_per_gene(results / "per_gene.csv")
    figures.plot_correlations(per_gene, results / "per_gene_correlation.png")
    sizes = results / "sample_size.json"
    if sizes.exists():
        figures.plot_sample_size(
            json.loads(sizes.read_text()), results / "sample_size.png"
        )
    parts = figures.variance_parts_from_results(results)
    figures.plot_variance_parts(parts, results / "variance_parts.png")
    for path in sorted(results.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
