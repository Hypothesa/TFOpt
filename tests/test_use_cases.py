"""The three use cases of the docs (docs/examples/), run as published on the shipped synthetic example."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from tfopt.bundle import check_bundle
from tfopt.examples import TRUE_ALPHA, example_inputs, write_example

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"


def _env():
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg", JAX_PLATFORMS="cpu")
    env.pop("TFOPT_CONFIG", None)  # the use cases name their configuration (or need none)
    return env


def test_example_project_is_generated_not_shipped(tmp_path):
    import tfopt.examples
    pkg = Path(tfopt.examples.__file__).parent
    assert not [p for p in pkg.rglob("*") if p.suffix in (".csv", ".xlsx", ".tsv")]
    paths = example_inputs(tmp_path / "gen")
    assert all(p.exists() for p in paths.values())
    cfg = write_example(tmp_path / "p")
    assert cfg.name == "config.toml" and (tmp_path / "p" / "data" / "network" / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        write_example(tmp_path / "p")


def test_cli_use_case(tmp_path):
    # `tfopt` and `tfopt-local` as the console scripts would run them (the clone is not installed in the env)
    prelude = (f'tfopt() {{ "{sys.executable}" -m tfopt "$@"; }}\n'
               f'tfopt-local() {{ "{sys.executable}" -m tfopt.local "$@"; }}\nset -e\n')
    script = prelude + (EXAMPLES / "cli_example.sh").read_text()
    r = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=_env(), capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = tmp_path / "my_study" / "results_tfopt"
    assert check_bundle(res / "results_tfopt.tfopt.zip").ok
    assert (res / "readout" / "knockout_effects.csv").exists() and (res / "curve_similarity.csv").exists()


def test_library_use_case(tmp_path):
    r = subprocess.run([sys.executable, str(EXAMPLES / "library_example.py")], cwd=tmp_path, env=_env(),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "bundle ok: True" in r.stdout


def test_script_use_case(tmp_path):
    r = subprocess.run([sys.executable, str(EXAMPLES / "run_tfopt.py"), "--out", "out"], cwd=tmp_path, env=_env(),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "(valid)" in r.stdout and "(start" in r.stdout and "accepted)" in r.stdout
    alpha = pd.read_excel(tmp_path / "out" / "tfopt_results.xlsx", sheet_name="Alpha Values")
    assert alpha.groupby("mRNA")["Value"].sum().sub(1).abs().max() < 1e-9
    # the example's targets are built from known weights: the fit recovers them
    fitted = alpha.set_index(["mRNA", "TF"])["Value"]
    for target, weights in TRUE_ALPHA.items():
        for tf, value in weights.items():
            assert abs(fitted[(target, tf)] - value) < 1e-3, (target, tf)
    assert (tmp_path / "out" / "readout" / "regulatory_load.csv").exists()


def test_script_use_case_requires_the_declarations(tmp_path):
    paths = example_inputs(tmp_path / "in")
    r = subprocess.run([sys.executable, str(EXAMPLES / "run_tfopt.py"), "--input1", str(paths["input1"]),
                        "--input3", str(paths["input3"]), "--network", str(paths["network"])],
                       cwd=tmp_path, env=_env(), capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "--time-unit" in r.stderr
