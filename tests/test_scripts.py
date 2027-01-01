import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_script_writes_the_data_summary_as_strict_json(tmp_path, monkeypatch):
    module = load_script("prepare_data")
    monkeypatch.setattr(
        module.prepare, "build", lambda paths, out: {"share": float("nan"), "n": 3}
    )
    target = tmp_path / "data_summary.json"
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--summary", str(target)])
    module.main()
    text = target.read_text()
    assert "NaN" not in text
    assert json.loads(text) == {"share": None, "n": 3}
