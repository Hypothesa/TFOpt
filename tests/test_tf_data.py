"""TFs without data: the conditional α, β that were not fitted, tf_data_fallback and own-gene edges (issue #26).

Invented data: the example study, in which TFD has no series and loses its edge to G4.
"""
import io
import json
import tempfile
import zipfile

import pandas as pd
import pytest

from tfopt import api
from tfopt.bundle import check_bundle
from tfopt.examples import ACCESSIONS, example_tables, write_example, write_example_study

TFA, TFB, TFC, TFD = (ACCESSIONS[k] for k in ("TFA", "TFB", "TFC", "TFD"))
G1, G2, G3, G4 = (ACCESSIONS[k] for k in ("G1", "G2", "G3", "G4"))
FAST = {"plots": False, "fit_analysis": False, "report": False, "n_jobs": 1}


def _run(study, **settings):
    return api.run(api.load_study(study, **{**FAST, **settings}), quiet=True)


def _tables(bundle, *names):
    with zipfile.ZipFile(bundle) as z:
        found = {n.rsplit("/", 1)[-1][:-8]: n for n in z.namelist() if "/tables/" in n and n.endswith(".parquet")}
        return [pd.read_parquet(io.BytesIO(z.read(found[n]))) for n in names]


def _manifest(bundle):
    with zipfile.ZipFile(bundle) as z:
        return json.loads(z.read(next(n for n in z.namelist() if n.endswith("manifest.json"))))


def _give_tfd_an_mrna(study):
    """TFD gets an mRNA series, so every TF has data."""
    book = pd.read_excel(study / "data.xlsx", sheet_name=None)
    mrna = book["mrna"]
    row = mrna.iloc[[0]].copy()
    row["protein"] = TFD
    book["mrna"] = pd.concat([mrna, row], ignore_index=True)
    with pd.ExcelWriter(study / "data.xlsx") as out:
        for name, frame in book.items():
            frame.to_excel(out, sheet_name=name, index=False)


@pytest.fixture(scope="module")
def default(tmp_path_factory):
    return _run(write_example_study(tmp_path_factory.mktemp("default") / "s"))


def test_conditional_is_set_exactly_on_the_targets_that_lost_a_tf(default):
    alpha = pd.read_excel(default.workbook, sheet_name="Alpha Values")
    assert set(alpha.loc[alpha["Conditional"], "mRNA"]) == {G4}
    (edges,) = _tables(default.bundle, "edge_weights")
    assert set(edges.loc[edges["conditional"], "mrna"]) == {G4} and edges["conditional"].notna().all()
    data = _manifest(default.bundle)["tf_data"]
    assert data["fallback"] == "drop" and [t["tf"] for t in data["tfs_without_data"]] == [TFD]
    assert data["conditional_targets"] == [{"target_id": G4, "lost_tfs": [TFD], "remaining_tfs": [TFA, TFB]}]
    assert data["dropped_edges"] == [{"source_id": TFD, "target_id": G4}]
    assert any(w["code"] == "conditional_weights" for w in _manifest(default.bundle)["warnings"])
    assert check_bundle(default.bundle).ok


def test_no_alpha_is_conditional_when_every_tf_has_data(tmp_path):
    study = write_example_study(tmp_path / "s")
    _give_tfd_an_mrna(study)
    r = _run(study)
    alpha = pd.read_excel(r.workbook, sheet_name="Alpha Values")
    assert not alpha["Conditional"].any() and TFD in set(alpha["TF"])
    data = _manifest(r.bundle)["tf_data"]
    assert data["tfs_without_data"] == [] and data["dropped_edges"] == [] and data["conditional_targets"] == []


def test_the_dropped_edges_of_the_bundle_are_those_of_validate(default):
    report = api.validate(api.load_study(default.config.study, **FAST))
    from_validate = {(r.Source, r.Target) for r in report.skipped.itertuples() if str(r.reason).startswith("TF ")}
    from_bundle = {(e["source_id"], e["target_id"]) for e in _manifest(default.bundle)["tf_data"]["dropped_edges"]}
    assert from_validate == from_bundle == {(TFD, G4)}
    checks = report.checks.set_index("check")
    assert checks.loc["targets that lost a TF", "status"] == "warning" and G4 in checks.loc["targets that lost a TF",
                                                                                                "detail"]


def test_beta_status_says_which_beta_were_not_fitted(default):
    beta = pd.read_excel(default.workbook, sheet_name="Beta Values")
    status = beta.groupby("TF")["Status"].agg(set).to_dict()
    # TFA: protein and sites; TFC: its mRNA and sites (several series); TFB: its protein only (one series)
    assert status == {TFA: {"fitted"}, TFB: {"fixed_single_series"}, TFC: {"fitted"}}
    assert beta.loc[beta["TF"] == TFB, "Value"].tolist() == [pytest.approx(1.0)]
    (reg,) = _tables(default.bundle, "regulator_weights")
    assert dict(zip(reg["tf"], reg["beta_status"])) == {TFA: "fitted", TFB: "fixed_single_series", TFC: "fitted"}


def test_one_site_alone_is_a_single_series():
    from tfopt.processing.tfdata import beta_status
    assert beta_status(1) == "fixed_single_series" and beta_status(2) == beta_status(5) == "fitted"


def test_error_stops_the_run_and_validate_says_why(tmp_path):
    study = write_example_study(tmp_path / "s")
    with pytest.raises(api.InputError, match=f"TF.*without data.*{TFD}.*tf_data_fallback"):
        _run(study, tf_data_fallback="error")
    report = api.validate(api.load_study(study, **FAST, tf_data_fallback="error"))
    assert not report.ok
    row = report.checks.set_index("check").loc["TF without series"]
    assert row["status"] == "error" and TFD in row["detail"] and G4 in row["detail"]


def test_drop_targets_leaves_out_every_target_that_lost_a_tf(tmp_path):
    study = write_example_study(tmp_path / "s")
    r = _run(study, tf_data_fallback="drop_targets")
    alpha = pd.read_excel(r.workbook, sheet_name="Alpha Values")
    assert G4 not in set(alpha["mRNA"]) and not alpha["Conditional"].any()
    data = _manifest(r.bundle)["tf_data"]
    assert data["targets_dropped"] == [G4] and data["conditional_targets"] == []
    assert {(e["source_id"], e["target_id"]) for e in data["dropped_edges"]} == {(TFA, G4), (TFB, G4), (TFD, G4)}
    report = api.validate(api.load_study(study, **FAST, tf_data_fallback="drop_targets"))
    assert report.ok and report.coverage["targets_used"] == 3
    assert {r.Target for r in report.skipped.itertuples() if "drop_targets" in str(r.reason)} == {G4}


def test_the_fallback_is_checked():
    with pytest.raises(ValueError, match="tf_data_fallback"):
        api.RunConfig(study="x", tf_data_fallback="latent")


def test_a_tf_regulating_its_own_gene_is_listed(tmp_path):
    from tfopt.processing.ptmweave_net import convert_input4
    config = write_example(tmp_path)
    _, _, edges = example_tables()
    edges = pd.concat([edges, pd.DataFrame([(TFC, TFC)], columns=["Source", "Target"])], ignore_index=True)
    with tempfile.TemporaryDirectory() as tmp:
        table = f"{tmp}/input4.csv"
        edges.to_csv(table, index=False)
        import shutil
        shutil.rmtree(tmp_path / "data" / "network")
        convert_input4(table, tmp_path / "data" / "network", licence="BSD-3-Clause (invented example data)",
                       redistributable=True)
    report = api.validate(api.load_config(config))
    row = report.checks.set_index("check").loc["TFs regulating their own gene"]
    assert row["status"] == "warning" and row["count"] == 1 and "its series is that gene's mRNA" in row["detail"]
    r = api.run(api.load_config(config, **FAST), quiet=True)
    own = _manifest(r.bundle)["tf_data"]["own_gene_edges"]
    assert own == [{"source_id": TFC, "target_id": TFC, "series": "mrna"}]
    assert any(w["code"] == "own_gene_edges" for w in _manifest(r.bundle)["warnings"])


def test_drop_targets_that_leaves_no_target_is_an_input_error(tmp_path):
    import shutil
    from tfopt.processing.ptmweave_net import convert_input4
    config = write_example(tmp_path)
    _, _, edges = example_tables()
    extra = pd.DataFrame([(TFD, g) for g in (G1, G2, G3)], columns=["Source", "Target"])  # TFD has no data
    with tempfile.TemporaryDirectory() as tmp:
        table = f"{tmp}/input4.csv"
        pd.concat([edges, extra], ignore_index=True).to_csv(table, index=False)
        shutil.rmtree(tmp_path / "data" / "network")
        convert_input4(table, tmp_path / "data" / "network", licence="BSD-3-Clause (invented example data)",
                       redistributable=True)
    with pytest.raises(api.InputError, match="drop_targets"):
        api.run(api.load_config(config, **FAST, tf_data_fallback="drop_targets"), quiet=True)
