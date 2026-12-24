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


# ------------------------------------------------------------------------------------------------------ round 2

from tfopt.bundle.build import build_tables  # noqa: E402
from tfopt.bundle.contract import check_bundle  # noqa: E402


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """A fit with its plots and report.html, as a run writes them by default."""
    study = write_example_study(tmp_path_factory.mktemp("drawn") / "study", n_starts=2)
    return tfopt.TFOpt(study).fit(quiet=True)


def test_round_2_tables_are_those_of_network_readout(fitted):
    ref = network_readout(fitted.results_dir)
    for method, name in (("effects", "regulatory_effect_summary"), ("bounds", "beta_bound_pressure"),
                         ("quality", "fit_quality"), ("warnings", "warnings")):
        pd.testing.assert_frame_equal(getattr(fitted, method)(), ref[name])
    pd.testing.assert_frame_equal(fitted.dominant(), ref["target_dominant_regulators"])
    gene = ref["target_dominant_regulators"]["mRNA"].iloc[0]
    pd.testing.assert_frame_equal(fitted.dominant(gene), ref["target_dominant_regulators"].query("mRNA == @gene"))
    pd.testing.assert_frame_equal(fitted.components(), ref["protein_phosphosite_components"])
    tf = ref["protein_phosphosite_components"]["TF"].iloc[0]
    pd.testing.assert_frame_equal(fitted.components(tf), ref["protein_phosphosite_components"].query("TF == @tf"))
    with pytest.raises(KeyError, match="no TF"):
        fitted.components("NOPE")


def test_activity_and_checks_are_those_of_build_tables(fitted):
    tables, _ = build_tables(fitted.results_dir)
    pd.testing.assert_frame_equal(fitted.activity(), tables["tf_activity"])
    checks = fitted.checks()
    assert list(checks) == ["constraint_checks", "kkt_conditions", "prediction_check"]
    for name, table in checks.items():
        pd.testing.assert_frame_equal(table, tables[name])


def test_edges_carry_both_signs(fitted):
    tables, _ = build_tables(fitted.results_dir)
    edges = fitted.edges()
    ref = network_readout(fitted.results_dir)["edge_contributions"]
    pd.testing.assert_frame_equal(edges[list(ref.columns)], ref)
    net = tables["network_edges"].set_index(["mrna", "tf"])["sign"]
    weights = tables["edge_weights"].set_index(["mrna", "tf"])["network_sign"]
    keys = list(zip(edges["mRNA"], edges["TF"]))
    assert edges["sign"].tolist() == [net.get(k) for k in keys]
    assert edges["network_sign"].tolist() == [weights.get(k) for k in keys]
    gene = edges["mRNA"].iloc[0]
    assert set(fitted.edges(gene)["mRNA"]) == {gene}


def test_similarity_curves_weights_and_starts_come_from_the_run(fitted):
    from tfopt.analysis import curve_similarity, load_run
    run = load_run(fitted.results_dir)
    sim = fitted.similarity()
    ref = curve_similarity(run.observed, run.estimated, run.time_points)
    pd.testing.assert_frame_equal(sim, ref)
    pd.testing.assert_frame_equal(sim.attrs["summary"], ref.attrs["summary"])
    curves = fitted.curves()
    assert list(curves.columns) == ["mRNA", "time", "observed", "fitted"]
    obs = run.observed.set_index("mRNA")
    est = run.estimated.set_index("mRNA")
    assert len(curves) == obs.size
    for r in curves.sample(5, random_state=0).itertuples():
        k = list(run.time_points).index(r.time)
        assert r.observed == obs.loc[r.mRNA].iloc[k] and r.fitted == est.loc[r.mRNA].iloc[k]
    gene = curves["mRNA"].iloc[0]
    assert set(fitted.curves(gene)["mRNA"]) == {gene}
    results = api.read_results(fitted.results_dir)
    w = fitted.weights()
    pd.testing.assert_frame_equal(w["alpha"], results.sheets["Alpha Values"])
    pd.testing.assert_frame_equal(w["beta"], results.sheets["Beta Values"])
    pd.testing.assert_frame_equal(fitted.starts(), results.multistart)


def test_check_and_verify(fitted, tmp_path):
    pd.testing.assert_frame_equal(fitted.check(), api.validate(fitted.config()).checks)
    report = fitted.verify()
    assert report.ok and report == check_bundle(fitted.bundle)
    bare = tfopt.TFOpt(write_example_study(tmp_path / "s", n_starts=2)).fit(bundle=False, **FAST)
    with pytest.raises(FileNotFoundError, match="bundle=True"):
        bare.verify()


def test_write_tables_writes_what_tfopt_readout_writes(fitted, tmp_path):
    from tfopt.cli import main
    out = fitted.write_tables(tmp_path / "mine")
    assert out == tmp_path / "mine"
    assert main(["readout", str(fitted.results_dir), "--out", str(tmp_path / "cli")]) == 0
    mine, cli = (sorted(p.name for p in d.glob("*.csv")) for d in (out, tmp_path / "cli"))
    assert mine == cli and "regulatory_load.csv" in mine
    for name in mine:
        assert (out / name).read_bytes() == (tmp_path / "cli" / name).read_bytes()


def test_page_is_the_network_of_tfopt_network(fitted, tmp_path):
    pytest.importorskip("gravis")
    from tfopt.cli import main
    page = fitted.page(path=tmp_path / "mine.html")
    assert page == tmp_path / "mine.html" and page.read_text().lstrip().startswith("<")
    assert main(["network", str(fitted.results_dir), "--out", str(tmp_path / "cli.html")]) == 0
    assert len(page.read_text()) == len((tmp_path / "cli.html").read_text())
    with pytest.raises(ValueError):
        fitted.page(mode="nope")


def test_plot_constraints_renders_make_tfopt_constraints_graph_dot(fitted, monkeypatch):
    import shutil
    from tfopt.analysis import diagrams
    seen = {}
    real = diagrams.make_tfopt_constraints_graph_dot

    def spy(outfile=None, **kw):
        seen.update(kw)
        return real(outfile, **kw)
    monkeypatch.setattr(diagrams, "make_tfopt_constraints_graph_dot", spy)
    if shutil.which("dot") is None:
        with pytest.raises(RuntimeError, match="Graphviz renderer missing"):
            fitted.plot_constraints()
        return
    fig = fitted.plot_constraints()
    assert isinstance(fig, matplotlib.figure.Figure) and fig.axes[0].images
    assert (seen["lower_bound"], seen["upper_bound"]) == (-4.0, 4.0)


def test_figures_and_report_page_are_the_files_the_run_wrote(drawn, fitted):
    figures = drawn.figures()
    assert figures and all(p.is_file() and p.suffix in (".png", ".svg", ".pdf", ".html") for p in figures.values())
    assert all(drawn.results_dir in p.parents for p in figures.values())
    assert not any(p.name == "report.html" for p in figures.values())
    assert any(k.endswith("_model_fit_.png") for k in figures) and any(k.endswith("_model_fit_.html") for k in figures)
    assert drawn.report_page() == drawn.results_dir / "report.html"
    with pytest.raises(FileNotFoundError, match="plots=True"):
        fitted.figures()
    with pytest.raises(FileNotFoundError, match="report=True"):
        fitted.report_page()


def test_no_method_switches_the_backend_or_imports_pyplot_modules(fitted, tmp_path):
    import subprocess
    import sys
    code = (f"import matplotlib, sys; matplotlib.use('svg'); import tfopt; t = tfopt.TFOpt({str(fitted.study)!r}); "
            "[getattr(t, m)() for m in ('load', 'knockouts', 'activity', 'dominant', 'effects', 'components', 'bounds', "
            "'quality', 'similarity', 'curves', 'edges', 'weights', 'starts', 'checks', 'warnings', 'verify')]; "
            "t.plot_load(); "
            "assert matplotlib.get_backend() == 'svg', matplotlib.get_backend(); "
            "assert 'tfopt.fitanalysis.figures' not in sys.modules and 'tfopt.fitanalysis.helpers.plotter' not in "
            "sys.modules")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-1500:]
