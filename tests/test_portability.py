"""TFOpt outside its Pixi environment (issues #28 and #29): pandas 3, a pip install, a plain script.

pandas 3 always uses copy-on-write, so arrays from ``to_numpy()`` can be read-only. pandas 2 does the same with the
option ``mode.copy_on_write``, so these tests run in the locked environment too. Invented data only.
"""
import contextlib
import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.examples import write_example, write_example_study

ROOT = Path(__file__).resolve().parents[1]
FAST = {"plots": False, "fit_analysis": False, "report": False, "bundle": False, "n_jobs": 1}


def copy_on_write():
    """pandas 3's copy-on-write: always on in pandas 3, an option in pandas 2."""
    if int(pd.__version__.split(".")[0]) >= 3:
        return contextlib.nullcontext()
    return pd.option_context("mode.copy_on_write", True)


# ------------------------------------------------------------------------------------------------ #28: pandas 3

def test_pandas_3_is_allowed():
    from packaging.requirements import Requirement
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    pandas = next(Requirement(d) for d in deps if Requirement(d).name == "pandas")
    assert pandas.specifier.contains("2.3.3") and pandas.specifier.contains("3.1.2")
    assert not pandas.specifier.contains("4.0.0")


def test_fill_gaps_with_read_only_arrays(tmp_path):
    config = write_example(tmp_path)
    path = tmp_path / "data" / "input1.csv"
    f = pd.read_csv(path)
    f.loc[0, "5"] = np.nan
    f.to_csv(path, index=False)
    with copy_on_write():
        report = api.validate(api.load_config(config, fill_gaps=True))
    assert report.ok, report.errors.to_dict("records")


def test_a_run_under_copy_on_write_gives_the_same_fit(tmp_path):
    ref = api.run(api.load_study(write_example_study(tmp_path / "ref", n_starts=2), **FAST), quiet=True)
    study = write_example_study(tmp_path / "cow", n_starts=2)
    with copy_on_write():
        # Everything a run writes, so that every code path that might write into a pandas array runs.
        result = api.run(api.load_study(study, n_jobs=1), quiet=True)
        from tfopt.analysis import network_readout
        tables = network_readout(result.results_dir)
    assert result.best_objective == ref.best_objective
    a, b = (pd.read_excel(r.workbook, sheet_name="Beta Values")["Value"].to_numpy() for r in (result, ref))
    np.testing.assert_array_equal(a, b)
    assert result.bundle is not None and not tables["regulatory_load"].empty


# --------------------------------------------------------------------------------- #29.1: workers and __main__

SCRIPT = """\
from pathlib import Path
with open({log!r}, "a") as f:
    f.write("ran\\n")
from tfopt import api
api.run(api.load_study({study!r}, n_starts=2, n_jobs=2, plots=False, fit_analysis=False, report=False,
                       bundle=False, results_dir={out!r}), quiet=True)
"""


@pytest.mark.parametrize("guarded", [False, True])
def test_a_script_runs_once_with_parallel_starts(tmp_path, guarded):
    study = write_example_study(tmp_path / "study", n_starts=2)
    log, out = tmp_path / "ran.txt", tmp_path / "out"
    code = SCRIPT.format(log=str(log), study=str(study), out=str(out))
    if guarded:
        code = "if __name__ == '__main__':\n" + textwrap.indent(code, "    ")
    script = tmp_path / "my_study.py"
    script.write_text(code)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                         env=env)
    assert run.returncode == 0, run.stderr[-3000:]
    assert log.read_text() == "ran\n"                      # the workers did not run the script again
    assert (out / "tfopt_results.xlsx").is_file()


def test_parallel_starts_leave_main_as_it_was():
    from tfopt.local.opt.workers import _main_hidden
    main = sys.modules["__main__"]
    before = {k: main.__dict__[k] for k in ("__file__", "__spec__") if k in main.__dict__}
    with _main_hidden():
        assert getattr(main, "__file__", None) is None and getattr(main, "__spec__", None) is None
    assert {k: main.__dict__[k] for k in ("__file__", "__spec__") if k in main.__dict__} == before


def test_main_stays_hidden_while_the_pool_runs(problem):
    """Pool replaces a worker that dies; the replacement is started while the pool runs, so __main__ stays hidden
    (and the thread limits stay set) until the pool has finished, not only while it starts."""
    import os
    from tfopt.local.opt.optrun import MultiStartConfig, run_optimizer_multistart
    main = sys.modules["__main__"]
    before = getattr(main, "__file__", None)
    seen = []

    def progress(done, total, result):
        seen.append((getattr(main, "__file__", None), getattr(main, "__spec__", None),
                     os.environ.get("OPENBLAS_NUM_THREADS")))

    cfg = MultiStartConfig(n_starts=3, seed=5, method="scipy-slsqp", tol=1e-10, maxiter=20000, n_jobs=2)
    p = problem
    run_optimizer_multistart(p["x0"], p["bounds"], p["cons"], *p["args"], cfg=cfg, progress=progress)
    assert len(seen) >= 3 and all(f is None and s is None and t == "1" for f, s, t in seen[:3]), seen
    assert getattr(main, "__file__", None) == before


def test_an_object_from_main_is_refused_before_the_workers_start(monkeypatch):
    import types
    from tfopt.local.opt.workers import solve_parallel
    main = types.ModuleType("__main__")
    exec("class Group(tuple):\n    pass\n", main.__dict__)
    monkeypatch.setitem(sys.modules, "__main__", main)
    payload = (np.zeros((2, 2)), [main.Group((0, 1))], ("args",), "scipy-slsqp")
    with pytest.raises(TypeError, match="defined in the main script"):
        solve_parallel(payload, [np.zeros(2)], 2)
    from tfopt.local.opt.workers import _from_main
    assert _from_main((np.zeros(3), [(0, 1)], {"a": 1.0}, "clip", None)) is None


# ------------------------------------------------------------------------------- #29.2: the diagram's packages

def test_the_viz_extra_names_the_diagram_and_network_packages():
    from packaging.requirements import Requirement
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    names = {Requirement(r).name for r in extras["viz"]}
    assert {"pydot", "gravis"} <= names


def test_a_missing_dot_program_says_install_graphviz(monkeypatch, tmp_path):
    from tfopt.analysis.diagrams import make_tfopt_diagram_dot
    monkeypatch.setattr("tfopt.analysis.diagrams.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="Graphviz renderer missing") as err:
        make_tfopt_diagram_dot(str(tmp_path / "d.png"), lower_bound=-4., upper_bound=4.)
    text = str(err.value)
    assert "`dot`" in text and "apt install graphviz" in text and "pip install" not in text  # not a pip package


def test_a_missing_pydot_names_the_viz_extra(monkeypatch, tmp_path):
    from tfopt.analysis.diagrams import make_tfopt_diagram_dot
    monkeypatch.setattr("tfopt.analysis.diagrams.shutil.which", lambda _: "/usr/bin/dot")
    monkeypatch.setitem(sys.modules, "pydot", None)          # import pydot raises ImportError
    with pytest.raises(RuntimeError, match="pydot is missing") as err:
        make_tfopt_diagram_dot(str(tmp_path / "d.png"), lower_bound=-4., upper_bound=4.)
    assert 'pip install "tfopt[viz]"' in str(err.value)


def test_a_missing_gravis_names_the_viz_extra(monkeypatch, tmp_path):
    import tfopt
    monkeypatch.setitem(sys.modules, "gravis", None)
    t = tfopt.TFOpt(write_example_study(tmp_path / "s", n_starts=2)).fit(**FAST)
    with pytest.raises(ImportError, match="needs gravis") as err:
        t.page()
    assert 'pip install "tfopt[viz]"' in str(err.value)


# ------------------------------------------------------------------------------------ #29.3: the RNA-grid error

def test_a_bad_row_without_a_site_is_named(tmp_path):
    """A protein row has no Psite (NaN in the CSV); the error label must still name the gene, under pandas 3 too."""
    config = write_example(tmp_path)
    path = tmp_path / "data" / "input1.csv"
    f = pd.read_csv(path)
    row = f.index[f["Psite"].isna()][0]
    f.loc[row, "5"] = np.nan
    f.to_csv(path, index=False)
    with copy_on_write():
        report = api.validate(api.load_config(config))
    detail = report.checks.set_index("check").loc["input1 time series values", "detail"]
    assert not report.ok and str(f.loc[row, "GeneID"]) in detail and "nan" not in detail


def test_rna_times_outside_the_ms_grid_are_named():
    from tfopt.processing.tfseries import align_to_rna
    with pytest.raises(ValueError) as err:
        align_to_rna(np.ones(3), [0., 10., 20.], [0., 5., 30., 40.])
    text = str(err.value)
    assert "[30, 40]" in text and "0 to 20 min" in text and "cannot be interpolated" in text
