"""TFs with incomplete data (issue #24): phosphosites only, and a missing value in a series.

Invented data: a study whose mRNA is computed from known weights, so a right model recovers them.
"""
import json

import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.bundle import check_bundle
from tfopt.cli import main
from tfopt.examples import ACCESSIONS, example_grids, example_tables, write_example, write_example_study
from tfopt.processing.prepare import fill_series
from tfopt.processing.tfseries import align_to_rna, base_row, build_tf_series, source_counts

TFA, TFB, TFC, G3 = (ACCESSIONS[k] for k in ("TFA", "TFB", "TFC", "G3"))
FAST = {"plots": False, "fit_analysis": False, "report": False, "n_jobs": 1}
MS, RNA = example_grids()


def _edit(study, **changes):
    book = pd.read_excel(study / "data.xlsx", sheet_name=None)
    for name, change in changes.items():
        book[name] = change(book[name].copy())
    with pd.ExcelWriter(study / "data.xlsx") as out:
        for name, frame in book.items():
            frame.to_excel(out, sheet_name=name, index=False)


def _times(frame):
    return [c for c in frame.columns if str(c).replace(".", "", 1).isdigit()]


def _sites_only(study, beta=(0.7, 0.3), both=True):
    """TFC acts through its sites with ``beta`` and has neither protein nor mRNA; G3 = 0.4 TFB + 0.6 TFC."""
    input1, _, _ = example_tables()
    cols = _times(input1)
    at = {(g, p if isinstance(p, str) else ""): align_to_rna(row, MS, RNA)
          for g, p, row in zip(input1["GeneID"], input1["Psite"], input1[cols].to_numpy(float))}
    active = beta[0] * at[(TFC, "S_5")] + beta[1] * at[(TFC, "Y_7")]

    def mrna(f):
        f = f[f["protein"] != TFC].copy()
        f.loc[f["protein"] == G3, _times(f)] = 0.4 * at[(TFB, "")] + 0.6 * active
        return f
    _edit(study, mrna=mrna, phospho=lambda f: f if both else f[~((f["protein"] == TFC) & (f["residue"] == "Y"))])


def _gap(study, sheet="protein", tf=TFA, at=3):
    def change(f):
        f.loc[f["protein"] == tf, _times(f)[at]] = np.nan
        return f
    _edit(study, **{sheet: change})


def _check(report, name):
    row = report.checks.set_index("check").loc[name]
    return row["status"], row["detail"]


@pytest.fixture()
def study(tmp_path):
    return write_example_study(tmp_path / "s", n_starts=3)


@pytest.mark.parametrize("both", [True, False], ids=["two sites", "one site"])
def test_a_tf_with_sites_only_is_fitted_from_them(study, both):
    _sites_only(study, (0.7, 0.3) if both else (1.0, 0.0), both)
    report = api.validate(api.load_study(study))
    assert report.ok and report.coverage["tfs_sites"] == 1 and TFC not in set(report.skipped["Source"])
    result = api.run(api.load_study(study, **FAST), quiet=True)
    assert result.accepted
    sheets = pd.read_excel(result.workbook, sheet_name=None)
    alpha = sheets["Alpha Values"].set_index(["mRNA", "TF"])["Value"]
    np.testing.assert_allclose([alpha[(G3, TFB)], alpha[(G3, TFC)]], [0.4, 0.6], atol=1e-3)
    beta = sheets["Beta Values"][lambda f: f["TF"] == TFC]
    assert beta["PSite"].tolist() == (["S_5", "Y_7"] if both else ["S_5"]) and set(beta["Source"]) == {"site"}
    np.testing.assert_allclose(beta["Value"], [0.7, 0.3] if both else [1.0], atol=1e-3)
    assert json.loads((result.results_dir / "run_config.json").read_text())["tf_sources"]["site"] == 1


def test_the_outputs_have_no_tf_level_row_for_it(study, tmp_path):
    """Workbook, bundle and readout agree: only the sites, each with its id, and the fit is rebuilt from them."""
    _sites_only(study)
    result = api.run(api.load_study(study, **FAST), quiet=True)
    assert main(["bundle", str(result.results_dir), "--out", str(tmp_path / "b")]) == 0
    assert check_bundle(tmp_path / "b").ok
    read = {n: pd.read_parquet(tmp_path / "b" / "tables" / f"{n}.parquet") for n in
            ("regulator_weights", "multistart_parameters", "reconstruction", "kkt_multipliers", "regulatory_effect_summary")}
    ids = [f"{TFC}-S-5-phospho", f"{TFC}-Y-7-phospho"]
    weights = read["regulator_weights"][lambda f: f["tf"] == TFC]
    assert weights["component"].tolist() == ["S_5", "Y_7"] and weights["site_id"].tolist() == ids
    labelled = read["multistart_parameters"][lambda f: (f["tf"] == TFC) & (f["parameter"] == "beta") & (f["start"] == 0)]
    assert labelled["site_id"].tolist() == ids
    params = np.load(tmp_path / "b" / "arrays" / "multistart_params.npy")
    manifest = json.loads((tmp_path / "b" / "manifest.json").read_text())
    np.testing.assert_allclose(params[manifest["selected_start"], labelled["index"]], weights["beta"], atol=1e-3)
    assert read["reconstruction"]["reproduced"].all()
    effect = read["regulatory_effect_summary"].set_index("tf").loc[TFC]
    assert effect["complete"] and np.isnan(effect["protein_signed_auc"]) and effect["phosphosite_signed_auc"] > 0
    assert main(["readout", str(result.results_dir), "--out", str(tmp_path / "r")]) == 0


def test_only_the_default_source_uses_the_sites_alone():
    input1, input3, _ = example_tables()
    input1, input3 = input1.drop(columns="gene"), input3[input3["GeneID"] != TFC].drop(columns="gene")
    grids = {"ms_time_points": MS, "rna_time_points": RNA}
    assert build_tf_series(input1, input3, **grids).sources[TFC] == "S_5"
    assert TFC in build_tf_series(input1, input3, source="mrna", **grids).excluded
    assert base_row("S_5") == ("S_5", "site") and base_row("mrna") == ("", "mrna")
    assert source_counts(["protein", "S_5", "mrna"]) == {"protein": 1, "mrna": 1, "first_site": 0, "site": 1}


def test_a_workbook_needs_a_source_column_to_have_no_tf_level_row(study):
    from tfopt.fitanalysis.workbook import load_workbook
    _sites_only(study)
    sheets = pd.read_excel(api.run(api.load_study(study, **FAST), quiet=True).workbook, sheet_name=None)
    load_workbook(sheets)
    sheets["Beta Values"] = sheets["Beta Values"].drop(columns="Source")
    with pytest.raises(ValueError, match="exactly one blank PSite"):
        load_workbook(sheets)


# ------------------------------------------------------------------------------------------------ gaps

def test_fill_series_keeps_the_data_and_never_extrapolates():
    t = [0, 1, 3, 10]
    out = fill_series([1.0, np.nan, 2.0, 1.5], t)
    assert out[[0, 2, 3]].tolist() == [1.0, 2.0, 1.5] and 1.0 < out[1] < 2.0
    assert fill_series([np.nan, 1, 2, 3], t) is None and fill_series([1, 2, 3, np.nan], t) is None
    assert fill_series([np.nan] * 4, t) is None


@pytest.mark.parametrize("sheet, tf, without, message", [
    ("protein", TFA, "excluded", "its phosphosites alone are used"),
    ("protein", TFB, "excluded", "the TF has no other series and is dropped"),
    ("phospho", TFC, "mrna", "the site is left out")])
def test_a_gap_says_what_it_does_and_can_be_filled(study, sheet, tf, without, message):
    _gap(study, sheet, tf)
    plain = api.validate(api.load_study(study))
    status, detail = _check(plain, "gaps in TF series")
    assert status == "warning" and "no value at 5 min" in detail and message in detail
    filled = api.validate(api.load_study(study, fill_gaps=True))
    assert "filled by interpolation" in _check(filled, "gaps in TF series")[1]
    assert filled.coverage["tfs_protein"] == 2 and filled.coverage["tfs_sites"] == 0
    assert not _check(filled, "entities without an id")[1]


def test_a_gap_that_changes_the_source_is_logged_and_filling_is_recorded(study, tmp_path):
    def with_mrna(f):
        row = f[f["protein"] == TFC].assign(protein=TFA, gene="TFA")
        return pd.concat([f, row], ignore_index=True)
    _edit(study, mrna=with_mrna)
    _gap(study)
    off, on = (api.run(api.load_study(study, results_dir=tmp_path / d, fill_gaps=d == "on", bundle=False, **FAST), quiet=True)
               for d in ("off", "on"))
    for result, words in ((off, "its mRNA is used instead"), (on, "filled by interpolation")):
        assert any(words in f.read_text() for f in (result.results_dir / "logs").glob("*.log"))
    record = [json.loads((tmp_path / d / "run_config.json").read_text()) for d in ("off", "on")]
    assert [r["tf_sources"]["mrna"] for r in record] == [2, 1]
    assert [(g["accession"], g["times_min"], g["filled"]) for r in record for g in r["gaps"]] == [
        (TFA, [5.0], False), (TFA, [5.0], True)]
    assert record[1]["config"]["fill_gaps"] is True and on.accepted


def test_an_end_gap_and_the_mrna_are_never_filled(study):
    _gap(study, at=0)
    _gap(study, "mrna", G3, at=2)
    p = api._prepare(api.load_study(study, fill_gaps=True))
    assert not any(g["filled"] for g in p.gaps) and len(p.gaps) == 2
    assert G3 not in set(p.input3["GeneID"]) and not ((p.input1["GeneID"] == TFA) & (p.input1["Psite"] == "")).any()


def test_separate_files_fill_or_refuse(tmp_path):
    config = write_example(tmp_path)
    path = tmp_path / "data" / "input1.csv"
    f = pd.read_csv(path)
    f.loc[0, "5"] = np.nan
    f.to_csv(path, index=False)
    assert not api.validate(api.load_config(config)).ok
    report = api.validate(api.load_config(config, fill_gaps=True))
    assert report.ok and "filled" in _check(report, "gaps in TF series")[1]
    assert main(["validate", "--config", str(config)]) != 0
    assert main(["validate", "--config", str(config), "--fill-gaps"]) == 0


def test_fill_gaps_is_a_yes_or_no(study):
    assert api.load_study(study).fill_gaps is False
    with pytest.raises(ValueError, match="true or false"):
        api.load_study(study, fill_gaps="yes")
