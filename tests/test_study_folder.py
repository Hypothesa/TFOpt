"""A PhosKinTime study folder as the one input: the same fit as separate files, and its rules.

Invented data only (``tfopt.examples``). The layout is that of PhosKinTime's CONTRACTS.md, section 4.
"""
import hashlib
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.bundle import check_bundle
from tfopt.cli import main
from tfopt.examples import ACCESSIONS, write_example, write_example_study
from tfopt.processing.study import StudyError, entities, prepare_study

SYMBOL = {a: s for s, a in ACCESSIONS.items()}


@pytest.fixture()
def study(tmp_path):
    return write_example_study(tmp_path / "s", n_starts=2)


def _book(study):
    return pd.read_excel(study / "data.xlsx", sheet_name=None)


def _write(study, sheets):
    with pd.ExcelWriter(study / "data.xlsx") as book:
        for name, frame in sheets.items():
            frame.to_excel(book, sheet_name=name, index=False)


def _edit(study, **changes):
    sheets = _book(study)
    for name, change in changes.items():
        sheets[name] = change(sheets[name].copy())
    _write(study, sheets)


def _times(frame):
    return [c for c in frame.columns if str(c).replace(".", "", 1).isdigit()]


def _hashes(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _same(a, b, rtol=1e-12):
    for name in ("input1", "input3", "input4"):
        x, y = getattr(a, name), getattr(b, name)
        assert list(x.columns) == list(y.columns)
        key = [c for c in ("GeneID", "Psite", "Source", "Target", "Sign") if c in x]
        x, y = (t.fillna({"Psite": ""}).sort_values(key).reset_index(drop=True) for t in (x, y))
        assert x[key].equals(y[key])
        rest = [c for c in x if c not in key]
        np.testing.assert_allclose(x[rest].to_numpy(float), y[rest].to_numpy(float), rtol=rtol)


# ------------------------------------------------------------------------------------------------ the same input

def test_a_study_gives_the_tables_of_the_separate_files(study, tmp_path):
    c = api.load_config(write_example(tmp_path / "files"))
    _same(prepare_study(study), api._prepare(c))
    report = api.validate(api.load_study(study))
    assert report.ok and report.checks.equals(api.validate(c).checks) and report.coverage == api.validate(c).coverage


def test_the_command_fits_a_study_and_leaves_its_files_alone(study, tmp_path):
    before = _hashes(study)
    assert main(["validate", str(study)]) == 0
    assert main(["run", str(study), "--no-plots", "--no-report"]) == 0
    out = study / "results_tfopt"
    assert {k: v for k, v in _hashes(study).items() if not k.startswith("results")} == before
    c = api.load_config(write_example(tmp_path / "files", n_starts=2), plots=False, fit_analysis=False, report=False)
    ref = api.run(c, quiet=True)
    a, b = (pd.read_excel(p, sheet_name="Alpha Values").sort_values(["mRNA", "TF"])["Value"].to_numpy()
            for p in (out / "tfopt_results.xlsx", ref.workbook))
    np.testing.assert_allclose(a, b, atol=1e-5)
    bundle = out / "results_tfopt.tfopt.zip"
    checked = check_bundle(bundle)
    assert checked.ok, checked.errors
    m = checked.manifest
    assert m["study"]["layers"]["phospho"]["sheet"] == "phospho" and m["study"]["files_sha256"]["data.xlsx"]
    assert [(i["name"], i["path"]) for i in m["source_inputs"]] == [("data", "provenance/inputs/data.xlsx")]
    net = m["network_provenance"]
    assert net["edges_file"] == "edges.parquet"
    assert net["edges_sha256"] == hashlib.sha256((study / "network/edges.parquet").read_bytes()).hexdigest()
    assert m["network_provenance"]["storage"] == "copy" and m["time"]["input1"]["time_unit"] == "min"
    with zipfile.ZipFile(bundle) as z:
        assert any(n.endswith("provenance/network/manifest.json") for n in z.namelist())
    assert main(["readout", str(out)]) == 0


def test_settings_come_from_tfopt_toml_and_config_replaces_it(study, tmp_path):
    settings = study / "tfopt.toml"
    c = api.load_study(study)
    assert c.study == study and c.n_starts == 2 and c.results_dir == study / "results_tfopt" and c.input1 is None
    assert "tfopt.toml" in prepare_study(study).study["files_sha256"]
    assert api.load_study(study, n_starts=3).n_starts == 3
    other = tmp_path / "other.toml"      # the same format; it replaces the file as a whole
    other.write_text("[tfopt]\nmaxiter = 77\n")
    c = api.load_config(other, study=study)
    assert (c.maxiter, c.n_starts, c.method, c.results_dir) == (77, 64, "scipy-slsqp", study / "results_tfopt")
    for text, what in (('[tfopt]\nnetwork = "x"\n', "network"), ('[tfopt]\nn_starts = 2\n[paths]\nresults_dir = "r"\n', "paths"),
                       ("n_starts = 2\n", "n_starts")):
        settings.write_text(text)
        with pytest.raises(ValueError, match=f"{what} cannot be set here"):
            api.load_study(study)
    settings.unlink()
    assert api.load_study(study).n_starts == 64
    config = study / "config.toml"       # PhosKinTime's file
    config.write_text('[study]\nname = "s"\n[networkmodel]\nn_starts = 1\n')
    c = api.load_config(config)
    assert c.study == study and c.n_starts == 64
    config.write_text('[study]\nname = "s"\n[tfopt]\nn_starts = 1\n')
    with pytest.raises(ValueError, match="tfopt.toml"):
        api.load_study(study)
    with pytest.raises(ValueError, match="holds every input"):
        api.RunConfig(study=study, time_unit="min")
    with pytest.raises(ValueError, match="condition"):
        api.RunConfig(input1="a", input3="b", network="n", results_dir="r", time_unit="min", value_type="linear_fc",
                      condition="EGF")


# ------------------------------------------------------------------------------------------------ declarations

def test_units_and_value_types_differ_per_sheet(study):
    ref = prepare_study(study)

    def seconds(f):
        return f.rename(columns={c: int(float(c) * 60) for c in _times(f)})

    def log2(f):
        f[_times(f)] = np.log2(f[_times(f)])
        return f

    def raw(f):
        f[_times(f)] = f[_times(f)] * 7.0
        return f
    _edit(study, protein=seconds, phospho=log2, mrna=lambda f: f)
    sheets = _book(study)
    sheets["meta"] = pd.DataFrame({"sheet": ["mrna", "protein", "phospho"], "time_unit": ["min", "s", "min"],
                                   "value_type": ["linear_fc", "linear_fc", "log2_fc"]})
    _write(study, sheets)
    p = prepare_study(study)
    _same(p, ref)
    assert p.values["input1"]["value_type"] == "mixed" and p.time["input1"]["times"] == ref.ms_time_points
    assert p.study["layers"]["protein"]["time_unit"] == "s"
    # an intensity is divided by its reference, a time or the first value
    _edit(study, mrna=raw)
    first = ref.input3.set_index("GeneID")
    for base in (5, "first"):
        sheets = _book(study)
        sheets["meta"] = pd.DataFrame({"sheet": ["mrna", "protein", "phospho"], "time_unit": ["min", "s", "min"],
                                       "value_type": ["intensity", "linear_fc", "log2_fc"], "baseline": [base, None, None]})
        _write(study, sheets)
        got = prepare_study(study).input3.set_index("GeneID")
        np.testing.assert_allclose(got.to_numpy(float), first.div(first["5"], axis=0).to_numpy(float), rtol=1e-12)


def test_declarations_are_required_and_must_agree(study):
    config = study / "config.toml"
    text = '[study]\nname = "s"\n'
    config.write_text(text + '\n[study.sources.mrna]\ntime_unit = "h"\n')
    with pytest.raises(StudyError, match="time_unit is 'min' in meta sheet and 'h'"):
        prepare_study(study)
    config.write_text(text + '\n[study.sources.other]\ntime_unit = "h"\n')
    with pytest.raises(StudyError, match="no layer reads"):
        prepare_study(study)
    config.write_text(text)
    sheets = _book(study)
    meta = sheets.pop("meta")
    _write(study, sheets)
    with pytest.raises(StudyError, match="no time_unit declared"):
        prepare_study(study)
    config.write_text(text + "".join(f'\n[study.sources.{s}]\ntime_unit = "min"\nvalue_type = "linear_fc"\n'
                                     for s in meta["sheet"]))
    assert prepare_study(study).time_points[0] == 5


# ------------------------------------------------------------------------------------------------ sheets

def test_mechanism_names_the_sheets_and_the_rows(study):
    ref = prepare_study(study)
    sheets = _book(study)
    sites = sheets.pop("phospho")
    other = sites.iloc[:1].assign(ptm="acetyl", residue="K")
    sheets["ptms"] = pd.concat([sites, other])
    sheets["meta"] = sheets["meta"].replace("phospho", "ptms")
    _write(study, sheets)
    with pytest.raises(StudyError, match="ptms feed no layer"):
        prepare_study(study)
    mechanism = study / "mechanism.toml"
    mechanism.write_text('[[observables]]\nlayer = "mrna"\n[[observables]]\nlayer = "protein"\n[[observables]]\n'
                         'layer = "phospho"\nsheet = "ptms"\nwhere = { ptm = "phosphorylation" }\n')
    p = prepare_study(study)
    _same(p, ref)
    assert p.unresolved.empty
    mechanism.write_text(mechanism.read_text().replace('where = { ptm = "phosphorylation" }\n', ""))
    assert prepare_study(study).unresolved["reason"].str.contains("not a phosphosite").tolist() == [True]
    mechanism.write_text('[[observables]]\nlayer = "phospho"\nbundle = "ptmcurve/x"\n')
    with pytest.raises(StudyError, match="bundle 'ptmcurve/x'.* not found"):  # a bundle layer is read (tests/test_study_bundle.py)
        prepare_study(study)


def test_headers_are_read_as_written(study):
    _edit(study, mrna=lambda f: f.rename(columns={c: f"x{k}" for k, c in enumerate(_times(f), 1)}))
    with pytest.raises(StudyError, match="convert-times"):
        prepare_study(study)
    from openpyxl import load_workbook
    shutil.copy(write_example_study(study.parent / "again") / "data.xlsx", study / "data.xlsx")
    book = load_workbook(study / "data.xlsx")
    book["mrna"].cell(1, 4).value = book["mrna"].cell(1, 3).value   # one time twice
    book.save(study / "data.xlsx")
    with pytest.raises(StudyError, match="more than once"):
        prepare_study(study)


# ------------------------------------------------------------------------------------------------ rows

def test_replicates_are_averaged_and_conditions_chosen(study):
    ref = prepare_study(study)

    def replicates(f):
        a, b = f.assign(replicate=1), f.assign(replicate=2)
        a[_times(f)], b[_times(f)] = f[_times(f)] * 0.5, f[_times(f)] * 1.5
        return pd.concat([a, b])
    _edit(study, mrna=replicates, phospho=replicates)
    p = prepare_study(study)
    _same(p, ref)
    assert p.study["layers"]["mrna"]["replicates"] == ["1", "2"]
    one = _book(study)
    _write(study, {**one, "mrna": one["mrna"].drop(columns="replicate")})
    with pytest.raises(StudyError, match="share a condition"):
        prepare_study(study)
    _write(study, {k: f if k == "meta" else pd.concat([f.assign(condition="EGF"), f.assign(condition="none").replace(
        {c: {v: 1.0 for v in f[c]} for c in _times(f)})]) for k, f in one.items()})
    with pytest.raises(StudyError, match="conditions EGF, none"):
        prepare_study(study)
    _same(prepare_study(study, "EGF"), ref)
    assert (prepare_study(study, "none").input3.drop(columns="GeneID").to_numpy(float) == 1).all()
    with pytest.raises(StudyError, match="no row of the condition 'x'"):
        prepare_study(study, "x")
    assert main(["validate", str(study)]) == 1 and main(["validate", str(study), "--condition", "EGF"]) == 0


def test_incomplete_series_are_left_out_and_listed(study):
    def gap(f):
        f.loc[f["gene"] == "G2", _times(f)[2]] = None
        return f
    _edit(study, mrna=gap, phospho=lambda f: pd.concat([f.assign(state=None), f.iloc[:1].assign(state="S10only")]))
    p = prepare_study(study)
    assert ACCESSIONS["G2"] not in set(p.input3["GeneID"])
    assert sorted(p.unresolved["status"]) == ["incomplete", "incomplete"]
    assert any("no value at 30 min" in r for r in p.unresolved["reason"])
    assert any("State series" in r for r in p.unresolved["reason"])


def test_protein_and_phospho_share_their_times(study):
    _edit(study, protein=lambda f: f.drop(columns=_times(f)[3]))
    with pytest.raises(StudyError, match="same times"):
        prepare_study(study)


# ------------------------------------------------------------------------------------------------ ids and network

def _named(study):
    def names(f):
        return f.assign(protein=f["protein"].map(SYMBOL)).drop(columns="gene")
    _edit(study, mrna=lambda f: pd.concat([names(f), names(f).iloc[:1].assign(protein="NOPE")]), protein=names, phospho=names)


def _answer(study, statuses=None):
    """What ``ptmweave map ids_input.csv -o ids.csv`` writes for the example's names."""
    asked = pd.read_csv(study / "ids_input.csv", dtype=str, keep_default_na=False)
    rows = []
    for k, r in enumerate(asked.itertuples(index=False), 1):
        acc = ACCESSIONS.get(r.protein, "")
        i = f"{acc}-{r.residue}-{r.position}-phospho" if acc and r.residue else acc
        rows.append((k, r.protein, i, acc, r.protein if acc else "", r.residue, r.position, r.ptm,
                     "ok" if acc else "unknown", "" if acc else "no such gene"))
    pd.DataFrame(rows, columns=["input_row", "input", "id", "accession", "gene", "residue", "position", "ptm", "status",
                                "reason"]).to_csv(study / "ids.csv", index=False)


def test_names_are_mapped_by_the_studys_id_table(study):
    ref = prepare_study(study)
    _named(study)
    with pytest.raises(StudyError, match="phoskintime study map"):
        prepare_study(study)
    assert main(["ids-input", str(study)]) == 0
    asked = pd.read_csv(study / "ids_input.csv", dtype=str, keep_default_na=False)
    assert list(asked.columns) == ["protein", "gene", "residue", "position", "ptm"]      # PhosKinTime's file
    with pytest.raises(StudyError, match="go together"):
        prepare_study(study)
    _answer(study)
    p = prepare_study(study)
    _same(p, ref)
    assert p.genes[ACCESSIONS["G1"]] == "G1"
    assert p.unresolved.to_dict("records") == [{"table": "input3", "input": "NOPE", "status": "unknown",
                                                "reason": "no such gene"}]
    _edit(study, mrna=lambda f: f.iloc[:-1])
    with pytest.raises(StudyError, match=r"does not list the data's entities \(0 new, 1 gone, e.g. \('NOPE'.*run phoskintime study map"):
        prepare_study(study)


def test_ptm_id_wins_and_must_agree(study):
    def with_id(f):
        return f.assign(ptm_id=[f"{p}-{r}-{n}-phospho" for p, r, n in zip(f["protein"], f["residue"], f["position"])])
    ref = prepare_study(study)
    _edit(study, phospho=lambda f: with_id(f).drop(columns=["protein", "residue", "position", "ptm"]))
    _same(prepare_study(study), ref)
    assert not entities(study)["residue"].any()
    shutil.copy(write_example_study(study.parent / "again") / "data.xlsx", study / "data.xlsx")
    _edit(study, phospho=lambda f: with_id(f).assign(position=f["position"] + 1))
    with pytest.raises(StudyError, match="disagree"):
        prepare_study(study)


def test_network_by_reference(study, tmp_path):
    config = study / "config.toml"
    config.write_text('[study]\nnetwork_storage = "reference"\nnetwork_build = "ptmweave build entities.csv -o network"\n')
    c = api.load_study(study, plots=False, fit_analysis=False, report=False, results_dir=tmp_path / "r")
    result = api.run(c, quiet=True)
    checked = check_bundle(result.bundle)
    assert checked.ok, checked.errors
    assert checked.manifest["network_provenance"]["storage"] == "reference"
    with zipfile.ZipFile(result.bundle) as z:
        assert not [n for n in z.namelist() if "network/" in n or n.endswith("input4.csv")]
    (study / "network/network_reference.json").write_text(json.dumps({"files_sha256": {}, "build": "x"}))
    with pytest.raises(StudyError, match="differ from"):
        prepare_study(study)
    (study / "network/edges.parquet").unlink()
    with pytest.raises(StudyError, match="ptmweave build entities.csv"):
        prepare_study(study)


def test_a_network_with_fewer_edges_than_its_manifest_says_is_refused(study):
    path = study / "network/edges.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="the manifest says"):
        prepare_study(study)


def test_the_study_shared_with_kinopt_and_phoskintime(tmp_path):
    """``tests/fixtures/ecosystem_study`` (KinOpt's repository holds the same files); ``tools/ecosystem_check.py`` runs all
    three tools on it. One target only, with the default plots."""
    from pathlib import Path
    folder = shutil.copytree(Path(__file__).parent / "fixtures" / "ecosystem_study", tmp_path / "study")
    before = _hashes(folder)
    result = api.run(api.load_study(folder), quiet=True)
    assert result.accepted and {k: v for k, v in _hashes(folder).items() if not k.startswith("results")} == before
    beta = api.read_results(result.results_dir).sheets["Beta Values"]
    np.testing.assert_allclose(beta["Value"], [1.25, -0.25], atol=1e-3)   # the weights the mRNA was made from
    m = check_bundle(result.bundle).manifest
    assert m["network_provenance"]["edges_sha256"] == before["network/edges.parquet"]
    assert m["network_provenance"]["edges_file"] == "edges.parquet" and m["values"]["input1"]["value_type"] == "mixed"


@pytest.mark.parametrize("size", [1, 0.1])
def test_the_second_shared_study_gives_the_weights_it_was_made_with(tmp_path, size):
    """``ecosystem_study_2``: TFs that share their targets, one a repressor. The curves follow from known weights,
    also when every change from the first time is ``size`` times as large (both groups of weights sum to 1)."""
    from pathlib import Path
    folder = shutil.copytree(Path(__file__).parent / "fixtures" / "ecosystem_study_2", tmp_path / "study")

    def smaller(log2):
        def change(f):
            t = _times(f)
            v = 1 + size * ((2 ** f[t] if log2 else f[t]) - 1)
            f[t] = np.log2(v) if log2 else v
            return f
        return change
    if size != 1:
        _edit(folder, protein=smaller(False), phospho=smaller(False), mrna=smaller(True))
    result = api.run(api.load_study(folder), quiet=True)
    assert result.accepted
    book = api.read_results(result.results_dir).sheets
    alpha = {(r.target_gene, r.tf_gene): r.Value for r in book["Alpha Values"].itertuples()}
    want = {"SUBA": {"TFA": 0.6, "TFB": 0.4}, "SUBB": {"TFA": 0.3, "TFB": 0.3, "TFC": 0.4}, "GEN1": {"TFB": 0.7, "TFC": 0.3}}
    assert alpha == pytest.approx({(g, tf): a for g, v in want.items() for tf, a in v.items()}, abs=0.01)
    beta = {(r.tf_gene, r.PSite if isinstance(r.PSite, str) else ""): r.Value for r in book["Beta Values"].itertuples()}
    assert beta == pytest.approx({("TFA", ""): 0.5, ("TFA", "S_5"): 0.5, ("TFB", ""): -0.8, ("TFB", "S_8"): 1.8,
                                  ("TFC", ""): 1.0}, abs=0.02)


def test_a_study_without_a_network_or_outside_paths_is_refused(study, tmp_path):
    config = study / "config.toml"
    config.write_text('[study]\nnetwork = "none"\n')
    with pytest.raises(StudyError, match="no network"):
        prepare_study(study)
    config.write_text('[study]\ndata = "../other.xlsx"\n')
    with pytest.raises(StudyError, match="outside"):
        prepare_study(study)
    config.write_text("[study]\n")
    shutil.rmtree(study / "network")
    with pytest.raises(StudyError, match="ptmweave network"):
        prepare_study(study)
    assert main(["run", str(tmp_path / "nowhere")]) == 2
