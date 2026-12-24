"""The example of docs/Documentation/python.md runs as written."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/Documentation/python.md"


def test_the_python_page_runs(tmp_path, monkeypatch):
    code = re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S)
    assert len(code) == 1
    monkeypatch.chdir(tmp_path)
    exec(compile(code[0], str(PAGE), "exec"), {})
    assert (tmp_path / "tf_load.png").stat().st_size > 0
    assert (tmp_path / "my_study/results_tfopt/run_config.json").is_file()


def test_the_page_is_in_the_nav():
    assert '"Documentation/python.md"' in (ROOT / "zensical.toml").read_text()
