import json

import numpy as np
import pytest

from expression_shift import figures


def test_per_gene_table_is_read_by_column_name(tmp_path):
    path = tmp_path / "per_gene.csv"
    path.write_text("gene_id,tss,r_mean\nA,10,-0.1\nB,20,-0.2\n")
    table = figures.read_per_gene(path)
    assert table["tss"].tolist() == [10.0, 20.0]
    assert table["r_mean"].tolist() == [-0.1, -0.2]
    assert "gene_id" not in table


def test_correlation_plot_is_written_and_small(tmp_path):
    rng = np.random.default_rng(0)
    per_gene = {
        key: rng.normal(0.0, 0.1, 80) for key in ("r_enet", "r_enet_shuffled", "r_mean")
    }
    figures.plot_correlations(per_gene, tmp_path / "r.png")
    assert 1_000 < (tmp_path / "r.png").stat().st_size < 300_000


def test_sample_size_plot_is_written_from_interval_summaries(tmp_path):
    def stats(mean):
        return {
            "r2_vs_gene_mean": mean,
            "r2_vs_gene_mean_ci": [mean - 0.01, mean + 0.01],
        }

    sizes = {
        "full_training_size": 356,
        "sizes": {
            key: {m: stats(0.01 * i) for m in ("mean", "ridge", "enet")}
            for i, key in enumerate(("50", "100", "200", "all"))
        },
    }
    figures.plot_sample_size(sizes, tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size < 300_000


def test_variance_parts_are_seed_averages_and_include_the_cnn_when_present(tmp_path):
    def entry(between, within):
        return {"r2_between_by_seed": between, "r2_within_by_seed": within}

    main = {
        "all_individuals": {
            "mean": entry([1.0, 1.0], [0.0, -0.02]),
            "ridge": entry([1.0, 0.98], [0.02, 0.04]),
            "enet": entry([1.0, 1.0], [0.01, 0.03]),
        }
    }
    (tmp_path / "main.json").write_text(json.dumps(main))
    parts = figures.variance_parts_from_results(tmp_path)
    assert parts["ridge"] == pytest.approx((0.99, 0.03))
    assert "sequence CNN\n(one fold)" not in parts
    cnn = {"models": {"cnn": entry([0.4, 0.6], [0.0, 0.0])}}
    (tmp_path / "cnn.json").write_text(json.dumps(cnn))
    with_cnn = figures.variance_parts_from_results(tmp_path)
    assert with_cnn["sequence CNN\n(one fold)"] == (0.5, 0.0)
    out = tmp_path / "v.png"
    figures.plot_variance_parts(parts, out)
    assert out.stat().st_size < 300_000
