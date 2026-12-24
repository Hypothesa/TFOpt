"""tfopt.TFOpt: one class over a study folder (as kinopt.KinOpt). Each method returns what the function it calls returns."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

import tfopt
from tfopt import api
from tfopt.analysis import network_readout
from tfopt.analysis.diagrams import make_tfopt_diagram_dot
from tfopt.examples import write_example_study

FAST = dict(plots=False, fit_analysis=False, report=False)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    study = write_example_study(tmp_path_factory.mktemp("facade") / "study", n_starts=2)
    return tfopt.TFOpt(study).fit(**FAST)


def _same_tables(a: dict, b: dict):
    assert a.keys() == b.keys()
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_fit_is_api_run_of_load_study(fitted, tmp_path):
    assert isinstance(fitted, tfopt.TFOpt)
    other = write_example_study(tmp_path / "study", n_starts=2)
    ref = api.run(api.load_study(other, **FAST), quiet=True)
    assert fitted.results_dir == fitted.study / "results_tfopt" and fitted.result.results_dir == fitted.results_dir
    assert fitted.result.best_objective == ref.best_objective
    a, b = (pd.read_excel(p, sheet_name="Alpha Values")["Value"].to_numpy() for p in (fitted.result.workbook, ref.workbook))
    np.testing.assert_array_equal(a, b)
    assert fitted.bundle == fitted.result.bundle and fitted.bundle.is_file()


def test_a_folder_with_a_result_opens_on_it(fitted):
    again = tfopt.TFOpt(fitted.study)
    assert again.result is None and again.bundle == fitted.bundle
    _same_tables(again.tables(), network_readout(fitted.results_dir))


def test_without_a_result_the_tables_say_to_fit(tmp_path):
    t = tfopt.TFOpt(write_example_study(tmp_path / "s", n_starts=2))
    assert t.bundle is None
    with pytest.raises(FileNotFoundError, match=r"\.fit\(\)"):
        t.load()


def test_condition_and_settings_reach_load_study(tmp_path):
    t = tfopt.TFOpt(write_example_study(tmp_path / "s", n_starts=2), condition="default")
    assert t.config(n_starts=3) == api.load_study(t.study, condition="default", n_starts=3)


def test_tables_are_those_of_network_readout(fitted):
    ref = network_readout(fitted.results_dir)
    _same_tables(fitted.tables(), ref)
    pd.testing.assert_frame_equal(fitted.load(), ref["regulatory_load"])
    pd.testing.assert_frame_equal(fitted.knockouts(), ref["knockout_effects"])
    pd.testing.assert_frame_equal(fitted.contributions(), ref["edge_contributions"])
    target = ref["edge_contributions"]["mRNA"].iloc[0]
    want = ref["edge_contributions"][ref["edge_contributions"]["mRNA"] == target]
    pd.testing.assert_frame_equal(fitted.contributions(target), want)
    with pytest.raises(KeyError, match="no target"):
        fitted.contributions("NOPE")


def test_plot_load_draws_the_load_table(fitted):
    fig = fitted.plot_load(top=2)
    assert isinstance(fig, matplotlib.figure.Figure)
    bars = fig.axes[0].patches
    load = fitted.load().head(2)
    assert [b.get_width() for b in bars] == pytest.approx(load["total_load_auc_abs"].tolist()[::-1])
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == load["TF"].tolist()[::-1]


def test_plot_diagram_renders_make_tfopt_diagram_dot(fitted, monkeypatch):
    import shutil
    seen = {}
    real = make_tfopt_diagram_dot

    def spy(outfile=None, **kw):
        seen.update(kw)
        return real(outfile, **kw)
    monkeypatch.setattr("tfopt.analysis.diagrams.make_tfopt_diagram_dot", spy)
    if shutil.which("dot") is None:
        with pytest.raises(RuntimeError, match="Graphviz renderer missing"):
            fitted.plot_diagram()
        return
    pytest.importorskip("pydot")
    fig = fitted.plot_diagram()
    assert isinstance(fig, matplotlib.figure.Figure) and fig.axes[0].images
    assert (seen["lower_bound"], seen["upper_bound"]) == (-4.0, 4.0)


def test_importing_tfopt_does_not_import_the_class_module():
    import subprocess
    import sys
    code = "import sys, tfopt; assert 'tfopt.facade' not in sys.modules; tfopt.TFOpt; assert 'tfopt.facade' in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
