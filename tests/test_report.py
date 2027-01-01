import json

from expression_shift import report


def scores(mean_r, counts, within=(0.01, 0.03)):
    return {
        "mean_r": mean_r,
        "mean_r_ci": [mean_r - 0.01, mean_r + 0.01],
        "genes_at_least_threshold_by_seed": counts,
        "n_constant_by_seed": [0, 0],
        "threshold": 0.2,
        "r2_between_by_seed": [0.98, 1.0],
        "r2_within_by_seed": list(within),
        "across_gene_r_by_seed": [1.0, 1.0],
        "mean_gene_r2_within": 0.02,
        "r2_vs_gene_mean": 0.01,
        "r2_vs_gene_mean_ci": [0.0, 0.02],
    }


def models(base):
    return {
        "mean": scores(-0.1, [0, 0]),
        "ridge": scores(base, [10, 12]),
        "enet": scores(base + 0.01, [11, 11]),
    }


def test_interval_and_seed_formats():
    assert report.ci(0.1234, [0.1, 0.2]) == "0.123 (0.100 to 0.200)"
    assert report.ci(float("nan"), [float("nan")] * 2) == "n/a"
    assert report.ci(0.0, [0.0, 0.0]) == "0.000"
    assert report.ci(0.5004, [0.4996, 0.5004]) == "0.500"
    assert report.ci(-0.0002, [-0.0066, 0.0066]) == "0.000 (-0.007 to +0.007)"
    assert report.ci(-0.005, [-0.012, 0.001]) == "-0.005 (-0.012 to +0.001)"
    assert report.ci(-0.008, [-0.014, -0.001]) == "-0.008 (-0.014 to -0.001)"
    assert report.over_seeds([-0.0002, 0.0001]) == "0.000 (sd 0.000)"
    assert report.over_seeds([0.1, 0.3]) == "0.200 (sd 0.141)"
    assert report.over_seeds([float("nan"), 0.3]) == "n/a"
    assert report.count_over_seeds([4, 4, 4]) == "4"
    assert report.count_over_seeds([3, 4, 5]) == "4.0 (3 to 5)"
    assert report.count_over_seeds([425.0, 425.0]) == "425"
    assert report.count_over_seeds([99.6, 99.6]) == "99.6"
    assert report.count_over_seeds([114.2, 114.4]) == "114.3 (114.2 to 114.4)"
    assert report.count_over_seeds([112.0, 116.6]) == "114.3 (112.0 to 116.6)"
    assert report.count_over_seeds([3.0, 5.0]) == "4.0 (3 to 5)"


def test_table_has_header_rule_and_rows():
    text = report.table(["a", "b"], [["1", "2"], ["3", "4"]])
    assert text.splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |", "| 3 | 4 |"]


def test_render_prints_the_main_tables_with_numbers_from_the_json(tmp_path):
    main = {
        "scale": {
            "genes": 5,
            "individuals": 20,
            "european": 15,
            "african": 5,
            "seeds": [0, 1],
            "folds": 5,
        },
        "observed_variance": {"between_share": 0.94},
        "all_individuals": models(0.12),
        "european_only": models(0.11),
    }
    shuffled = {
        "all_individuals": models(-0.09),
        "null_r_spread": {
            m: {"sd": 0.05, "p95": -0.01} for m in ("mean", "ridge", "enet")
        },
    }
    (tmp_path / "main.json").write_text(json.dumps(main))
    (tmp_path / "shuffled.json").write_text(json.dumps(shuffled))
    text = report.render(tmp_path)
    assert [part.splitlines()[0] for part in report.sections(tmp_path)] == [
        "### Held-out individuals, all genes",
        "### Shuffled genotype control",
    ]
    assert "Scale: 5 genes, 20 individuals (15 European, 5 African), 2 seeds" in text
    assert "| ridge | 0.120 (0.110 to 0.130) | 0.110 | 11.0 (10 to 12) | " in text
    assert "0.940 between genes and 0.060 within genes" in text
    assert "## Shuffled genotype control" in text
    assert "| elastic net | -0.080 | 0.050 | -0.010 | 11 |" in text


def test_render_skips_tables_without_a_results_file(tmp_path):
    assert report.render(tmp_path).strip() == ""


def ancestry_results():
    constant = {**scores(0.0, [0, 0]), "mean_r_ci": [0.0, 0.0]}
    constant["n_constant_by_seed"] = [425, 425]
    sizes = [72, 72, 72, 71, 71]
    per_fold = {m: {**s, "group_sizes": sizes} for m, s in models(0.11).items()}
    null_folds = {m: {**s, "group_sizes": sizes} for m, s in models(0.0).items()}
    return {
        "genes": 425,
        "european_individuals": 358,
        "african_individuals": 87,
        "within_european_per_fold": per_fold,
        "european_to_african": {**models(0.05), "mean": constant},
        "european_null_per_fold": null_folds,
        "african_null": models(-0.07),
    }


def test_ancestry_tables_score_one_fit_at_a_time_and_name_the_scale():
    text = report.ancestry_table(ancestry_results())
    assert text.startswith(
        "Genes: 425. European: 358 individuals in 5 folds of 71 to 72, one fit per "
        "fold. African: 87 individuals, one fit on all European individuals."
    )
    assert "mean r, European per fold (n = 71 to 72)" in text
    assert "mean r, African (n = 87)" in text
    assert "| gene mean | -0.100 (-0.110 to -0.090) | 0.000 | 0 | 0 | 0 | 425 |" in text
    assert (
        "| ridge | 0.110 (0.100 to 0.120) | 0.050 (0.040 to 0.060) "
        "| 11.0 (10 to 12) | 11.0 (10 to 12) | 0 | 0 |"
    ) in text


def test_ancestry_squared_error_table_has_both_r2_kinds_for_both_groups():
    text = report.ancestry_table(ancestry_results())
    assert "R2 against the gene-mean model, European per fold" in text
    assert "R2 against the gene-mean model, African" in text
    assert (
        "| ridge | 0.020 (sd 0.014) | 0.020 (sd 0.014) | 0.020 | 0.020 "
        "| 0.010 (0.000 to 0.020) | 0.010 (0.000 to 0.020) |"
    ) in text


def test_ancestry_references_say_the_pooled_protocol_is_not_comparable():
    text = report.ancestry_table(ancestry_results())
    assert (
        "mean r, African, shuffled genotype (pooled protocol, not comparable)" in text
    )
    assert "(pooled protocol, not comparable, n = 87)" in text
    assert "| ridge | 0.000 | 11.0 (10 to 12) | -0.070 | 11.0 (10 to 12) |" in text


def test_sample_size_table_labels_the_full_training_size():
    sizes = {
        "genes": 7,
        "full_training_size": 356,
        "sizes": {"50": models(0.02), "all": models(0.12)},
    }
    text = report.sample_size_table(sizes)
    assert text.startswith("Genes: 7.")
    assert "| 50 | -0.100 (-0.110 to -0.090) | 0.020 (0.010 to 0.030) |" in text
    assert "| all (356) | -0.100" in text
    assert "R2 against the gene mean, ridge" in text
    assert text.splitlines()[4].endswith(
        "| 0.010 (0.000 to 0.020) | 0.010 (0.000 to 0.020) |"
    )


def test_mlp_table_adds_the_shuffled_row_when_it_exists():
    mlp = {
        "genes": 107,
        "genes_total": 425,
        "models": {**models(0.12), "mlp": scores(0.05, [3, 4])},
        "shuffled": {**models(-0.09), "mlp": scores(-0.01, [0, 1])},
    }
    text = report.mlp_table(mlp)
    assert "Genes: 107 of 425" in text
    assert "| MLP | 0.050 (0.040 to 0.060) | 3.5 (3 to 4) | 0.020 |" in text
    assert "| MLP, shuffled genotype | -0.010 (-0.020 to 0.000) |" in text
    assert "| ridge, shuffled genotype | -0.090 (-0.100 to -0.080) |" in text
    assert "genes with r >= 0.2" in text


def test_cnn_table_lists_models_that_ran_and_skips_the_others():
    def by_seed(mean_r):
        s = scores(mean_r, [2, 4])
        return {
            "mean_r_by_seed": [mean_r, mean_r + 0.02],
            "genes_at_least_threshold_by_seed": s["genes_at_least_threshold_by_seed"],
            "n_constant_by_seed": [0, 4],
            "r2_between_by_seed": [0.9, 0.95],
            "r2_within_by_seed": [0.01, 0.03],
            "mean_gene_r2_within_by_seed": [0.01, 0.03],
            "across_gene_r_by_seed": [0.5, 0.7],
            "n_individuals_by_seed": [89, 89],
        }

    cnn = {
        "parameters": 17745,
        "window": 1024,
        "steps": 800,
        "batch": 128,
        "seeds": [0, 1],
        "models": {m: by_seed(0.1) for m in ("ridge", "enet", "cnn")},
    }
    cnn["models"]["mean"] = {
        **by_seed(0.0),
        "mean_r_by_seed": [0.0, 0.0],
        "n_constant_by_seed": [425, 425],
    }
    text = report.cnn_table(cnn)
    assert text.startswith("17745 parameters, 1024 bp window, 800 steps of 128 cells.")
    assert "seeds 0, 1; 89 individuals each" in text
    assert "| gene mean | 0.000 (sd 0.000) | 3.0 (2 to 4) | 425 |" in text
    assert (
        "| sequence CNN | 0.110 (sd 0.014) | 3.0 (2 to 4) | 2.0 (0 to 4) "
        "| 0.925 (sd 0.035) | 0.020 (sd 0.014) | 0.020 (sd 0.014) "
        "| 0.600 (sd 0.141) |"
    ) in text
    assert "shuffled" not in text.split("\n\n", 1)[1]


def test_null_counts_as_undefined_in_intervals_and_seed_means():
    assert report.ci(None, [None, None]) == "n/a"
    assert report.over_seeds([None, 0.3]) == "n/a"
