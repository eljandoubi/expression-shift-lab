import json
from pathlib import Path

from expression_shift import report

ROOT = Path(__file__).resolve().parents[1]


def constant_counts(node, found):
    """Collect every n_constant_by_seed list below a JSON node."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "n_constant_by_seed":
                found.append(value)
            else:
                constant_counts(value, found)
    return found


def test_every_table_in_the_readme_is_what_the_results_files_give():
    readme = (ROOT / "README.md").read_text()
    for section in report.sections(ROOT / "results"):
        assert section in readme


def test_the_pooled_results_hold_no_constant_prediction():
    for name in ("main", "shuffled", "sample_size", "mlp"):
        content = json.loads((ROOT / "results" / f"{name}.json").read_text())
        counts = constant_counts(content, [])
        assert counts and all(c == [0] * len(c) for c in counts), name
    ancestry = json.loads((ROOT / "results" / "ancestry.json").read_text())
    for part in ("within_european", "african_null"):
        counts = constant_counts(ancestry[part], [])
        assert counts and all(c == [0] * len(c) for c in counts), part
