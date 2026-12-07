from pathlib import Path

from expression_shift import report

ROOT = Path(__file__).resolve().parents[1]


def test_every_table_in_the_readme_is_what_the_results_files_give():
    readme = (ROOT / "README.md").read_text()
    for section in report.sections(ROOT / "results"):
        assert section in readme
