"""Declared inputs: times, value types, canonical ids and ptmweave networks (PhosKinTime's CONTRACTS.md).

The network fixture is ptmweave's invented ``example_network`` (v0.3.0), copied unchanged. Everything else is invented.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.bundle import check_bundle, make_bundle
from tfopt.examples import ACCESSIONS, TRUE_BETA, example_inputs, example_tables
from tfopt.processing.ids import ids_input, is_numbered_isoform, parse_id, read_ids, resolve, site_id
from tfopt.processing.prepare import declarations, prepare_inputs
from tfopt.processing.ptmweave_net import NetworkError, convert_input4, read_network, tf_edges

NET = Path(__file__).parent / "fixtures" / "ptmweave_example_network"
MIN = dict(time_unit="min", value_type="linear_fc")


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    return example_inputs(tmp_path_factory.mktemp("example"))


def _frames():
    input1, input3, _ = example_tables()
    return input1, input3


def _rename_times(frame, f):
    return frame.rename(columns={c: f(float(c)) for c in frame.columns if c not in ("GeneID", "gene", "Psite")})


def _times(frame):
    return [c for c in frame.columns if c not in ("GeneID", "gene", "Psite")]


# ------------------------------------------------------------------------------------------------ declarations

def test_nothing_is_assumed(example):
    for missing in ("time_unit", "value_type"):
        with pytest.raises(ValueError, match=f"{missing} must be declared"):
            prepare_inputs(example["input1"], example["input3"], example["network"], **{**MIN, missing: None})
        with pytest.raises(ValueError, match=missing):
            api.RunConfig(**example, results_dir="r", **{**MIN, missing: None})
    with pytest.raises(ValueError, match="needs a baseline"):
        declarations("min", "intensity")
    with pytest.raises(ValueError, match="input2"):
        declarations({"input1": "min", "input2": "h"}, "linear_fc")
    d = declarations("input1=s, input3=hours", {"input1": "log2_ratio", "input3": "FC"})
    assert (d["input1"]["time_unit"], d["input3"]["time_unit"]) == ("s", "h")
    assert (d["input1"]["value_type"], d["input3"]["value_type"]) == ("log2_fc", "linear_fc")


def test_positional_columns_name_the_converter(example):
    input1, input3 = _frames()
    old = input1.rename(columns={c: f"x{i}" for i, c in enumerate(_times(input1), 1)})
    with pytest.raises(ValueError, match="phoskintime convert-times"):
        prepare_inputs(old, input3, example["network"], **MIN)


def test_units_give_one_set_of_times(example):
    input1, input3 = _frames()
    ref = prepare_inputs(input1, input3, example["network"], **MIN)
    mixed = prepare_inputs(_rename_times(input1, lambda t: str(int(t * 60))), _rename_times(input3, lambda t: repr(t / 60)),
                           example["network"], time_unit={"input1": "s", "input3": "h"}, value_type="linear_fc")
    # 5 min is 300 s and 0.08333.. h: the two files must still meet at one time (matched by equality in the model)
    assert len(set(mixed.ms_time_points) & set(mixed.time_points)) == len(set(ref.ms_time_points) & set(ref.time_points)) == 8
    np.testing.assert_allclose(mixed.time_points, ref.time_points, rtol=1e-12)
    assert mixed.time["input1"]["time_unit"] == "s" and mixed.time["input1"]["times"][3] == 300
    np.testing.assert_array_equal(mixed.input1.iloc[:, 2:], ref.input1.iloc[:, 2:])


def test_repeated_header_is_refused(tmp_path, example):
    path = tmp_path / "input3.csv"
    path.write_text("GeneID,4,4\nZ9ZZG1,1,2\n")   # pandas would read the second column as 4.1
    with pytest.raises(ValueError, match="more than once"):
        prepare_inputs(example["input1"], path, example["network"], **MIN)


@pytest.mark.parametrize("kind, encode, baseline", [
    ("log2_fc", np.log2, None), ("intensity", lambda v: v * 1000.0, 0), ("log2_intensity", lambda v: np.log2(v * 1000.0), 0)])
def test_value_types_reach_linear_fold_changes(example, kind, encode, baseline):
    input1, input3 = _frames()
    cols = _times(input1)
    relative = input1.copy()
    if baseline is not None:   # an intensity series is relative to its own baseline
        relative[cols] = input1[cols].div(input1["0"], axis=0)
    given = input1.copy()
    given[cols] = encode(input1[cols].to_numpy())
    p = prepare_inputs(given, input3, example["network"], time_unit="min",
                       value_type={"input1": kind, "input3": "linear_fc"}, baseline={"input1": baseline})
    np.testing.assert_allclose(p.input1[cols], relative[cols], rtol=1e-12)
    np.testing.assert_array_equal(p.input3[_times(input3)], input3[_times(input3)])   # linear values: untouched
    assert p.values["input1"] == {"value_type": kind, "baseline": baseline, "no_reference": []}
    assert p.values["input3"]["value_type"] == "linear_fc" and p.values["fitted_scale"] == "linear_fc"


def test_series_without_a_reference_are_listed(example):
    input1, input3 = _frames()
    input1.loc[1, "0"], input1.loc[2, "0"] = 0.0, np.nan
    args = dict(time_unit="min", value_type={"input1": "intensity", "input3": "linear_fc"})
    p = prepare_inputs(input1, input3, example["network"], baseline={"input1": 0}, **args)
    assert p.values["input1"]["no_reference"] == ["Z9ZZT1 S_10", "Z9ZZT1 T_20"]
    assert set(p.unresolved.status) == {"no_reference"} and len(p.input1) == len(input1) - 2
    with pytest.raises(ValueError, match="not one of the measured times"):
        prepare_inputs(input1, input3, example["network"], baseline={"input1": 7}, **args)


# ------------------------------------------------------------------------------------------------ identifiers

def test_canonical_ids():
    assert parse_id("P04637") == ("P04637", "", None) and parse_id("P04637-S-15-phospho") == ("P04637", "S_15", "phospho")
    assert site_id("P04637", "S_15") == "P04637-S-15-phospho" and site_id("P04637", "") == "P04637"
    assert is_numbered_isoform("P04637-1") and is_numbered_isoform("P04637-2 S15") and not is_numbered_isoform("P04637-S-15-phospho")
    assert resolve("P04637", "S_15")["id"] == "P04637-S-15-phospho"
    for text, status in (("TP53", "unknown"), ("P04637-1", "isoform"), ("P04637-2", "isoform")):
        r = resolve(text)
        assert r["id"] is None and r["status"] == status and r["reason"]
    with pytest.raises(ValueError, match="disagrees"):
        resolve("P04637", "S_15", ptm_id="P04637-S-20-phospho")
    with pytest.raises(ValueError, match="canonical"):
        parse_id("TP53_S15")


def _ids_table(path, rows):
    """A `ptmweave map --key key` output."""
    pd.DataFrame([(k, i, k, d or "", (d or "").split("-")[0], g, "", "", "", s, r) for i, (k, d, g, s, r) in enumerate(rows, 1)],
                 columns=["key", "input_row", "input", "id", "accession", "gene", "residue", "position", "ptm", "status",
                          "reason"]).to_csv(path, index=False)
    return path


def _named_inputs():
    """The example with gene symbols in GeneID."""
    symbol = {a: s for s, a in ACCESSIONS.items()}
    return [t.drop(columns="gene").assign(GeneID=t["GeneID"].map(symbol)) for t in _frames()]


def _rows_for(*tables):
    rows = []
    for key, protein, residue, position, _ in ids_input(*tables).itertuples(index=False):
        acc = ACCESSIONS[protein]
        rows.append([key, site_id(acc, f"{residue}_{position}" if residue else ""), protein, "ok", ""])
    return rows


def test_names_become_ids_through_ptmweave_map(tmp_path, example):
    input1, input3 = _named_inputs()
    ref = prepare_inputs(*_frames(), example["network"], **MIN)
    with pytest.raises(ValueError, match="ptmweave map --key"):       # never guessed
        prepare_inputs(input1, input3, example["network"], **MIN)
    rows = _rows_for(input1, input3)
    p = prepare_inputs(input1, input3, example["network"], ids=_ids_table(tmp_path / "ids.csv", rows), **MIN)
    pd.testing.assert_frame_equal(p.input1, ref.input1)
    pd.testing.assert_frame_equal(p.input3, ref.input3)
    assert p.genes == ref.genes and p.genes["Z9ZZT1"] == "TFA"
    # one entity ambiguous, one missing from the table: both listed with the reason, neither fitted
    for r in rows:
        if r[0] == "TFB":
            r[1:] = [None, "", "ambiguous_gene", "TFB: Z9ZZT2, Z9ZZT9"]
    rows = [r for r in rows if r[0] != "TFA|S_10"]
    p = prepare_inputs(input1, input3, example["network"], ids=_ids_table(tmp_path / "ids2.csv", rows), **MIN)
    assert p.unresolved.to_dict("records") == [
        {"table": "input1", "input": "TFA S_10", "status": "unknown", "reason": "not in the id table"},
        {"table": "input1", "input": "TFB", "status": "ambiguous_gene", "reason": "TFB: Z9ZZT2, Z9ZZT9"}]
    assert "Z9ZZT2" not in set(p.input1.GeneID)


def test_two_rows_of_one_id_are_an_error(tmp_path, example):
    input1, input3 = _named_inputs()
    rows = _rows_for(input1, input3)
    for r in rows:
        if r[0] == "G2":
            r[1] = ACCESSIONS["G1"]
    with pytest.raises(ValueError, match="reach one id, Z9ZZG1"):
        prepare_inputs(input1, input3, example["network"], ids=_ids_table(tmp_path / "ids.csv", rows), **MIN)


@pytest.mark.parametrize("change, message", [
    (lambda t: t.assign(status="maybe"), "unknown status"), (lambda t: t.drop(columns="reason"), "missing columns"),
    (lambda t: t.drop(columns="key"), "one key column"), (lambda t: t.assign(id="TP53"), "not a canonical id"),
    (lambda t: pd.concat([t, t.iloc[:1].assign(id="Z9ZZG4")]), "listed twice")])
def test_bad_id_tables_are_refused(tmp_path, change, message):
    path = _ids_table(tmp_path / "ids.csv", _rows_for(*_named_inputs()))
    change(pd.read_csv(path, dtype=str, keep_default_na=False)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        read_ids(path)


# ------------------------------------------------------------------------------------------------ networks

def test_example_network_gives_its_tf_edge():
    edges, genes, record = tf_edges(read_network(NET))
    assert edges.to_dict("records") == [{"Source": "Q9ZZC3", "Target": "Q9ZZB2", "Sign": -1}]
    assert genes["Q9ZZC3"] == "TFC" and not any("-" in k for k in genes)
    # the phosphatase edge is reported and not used, like every edge that is not tf->gene
    assert record["edges_left_out"] == {"kinase_site": 2, "phosphatase": 1, "protein-protein": 2, "ptm<->ptm": 1}
    manifest = json.loads((NET / "manifest.json").read_text())
    assert record["input_sha256"] == manifest["input"]["sha256"] and record["licences"] == manifest["licences"]
    assert record["edges_sha256"] == hashlib.sha256((NET / "edges.parquet").read_bytes()).hexdigest()
    assert record["sources"]["omnipath"]["score_kind"] == manifest["sources"]["omnipath"]["score_kind"]
    assert record["score_used_as_weight"] is False and record["unmapped"] == manifest["unmapped"]


def test_csv_and_parquet_networks_agree(tmp_path):
    folder = shutil.copytree(NET, tmp_path / "net")
    for p in folder.glob("*.parquet"):
        p.unlink()
    a, b = tf_edges(read_network(NET)), tf_edges(read_network(folder))
    pd.testing.assert_frame_equal(a[0], b[0])
    assert a[1] == b[1] and a[2]["edges_left_out"] == b[2]["edges_left_out"]


@pytest.mark.parametrize("change, message", [
    (lambda m: m.update(format="ptmweave-network/2"), "reads 'ptmweave-network/1'"),
    (lambda m: m["sources"]["omnipath"].pop("score_kind"), "score_kind"),
    (lambda m: m["input"].pop("sha256"), "input.sha256"), (lambda m: m.pop("licences"), "licence")])
def test_unusable_networks_are_refused(tmp_path, change, message):
    folder = shutil.copytree(NET, tmp_path / "net")
    manifest = json.loads((folder / "manifest.json").read_text())
    change(manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(NetworkError, match=message):
        read_network(folder)


def test_scores_and_signs_never_change_the_edges(tmp_path):
    """Two sources of one edge are one edge; signs that disagree are recorded as 0 and counted."""
    net = read_network(NET)
    twice = net["edges"][net["edges"].edge_type == "tf->gene"].assign(sign=1, score=99.0)
    net["edges"] = pd.concat([net["edges"], twice], ignore_index=True)
    edges, _, record = tf_edges(net)
    assert edges.to_dict("records") == [{"Source": "Q9ZZC3", "Target": "Q9ZZB2", "Sign": 0}]
    assert record["edges_used"] == 1 and record["sign_conflicts"] == 1


def test_legacy_input4_is_converted_only(tmp_path):
    table = tmp_path / "input4.csv"
    pd.DataFrame([("TFA", "G1"), ("TFA", "G1"), ("TFA", "NOPE")], columns=["Source", "Target"]).to_csv(table, index=False)
    with pytest.raises(ValueError, match="no edge has canonical ids"):
        convert_input4(table, tmp_path / "none")
    ids = _ids_table(tmp_path / "ids.csv", [("TFA", "Z9ZZT1", "TFA", "ok", ""), ("G1", "Z9ZZG1", "G1", "ok", ""),
                                            ("NOPE", None, "", "unknown", "no such gene")])
    out = convert_input4(table, tmp_path / "net", ids=ids)
    assert out["edges"] == 1 and out["unresolved"].input.tolist() == ["NOPE"]
    edges, genes, record = tf_edges(read_network(tmp_path / "net"))
    assert edges.to_dict("records") == [{"Source": "Z9ZZT1", "Target": "Z9ZZG1", "Sign": 0}] and genes["Z9ZZT1"] == "TFA"
    assert record["licences"]["no_redistribution"] and record["sources"]["input4"]["score_kind"] == "none"
    assert record["input_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="licence"):
        convert_input4(table, tmp_path / "net2", ids=ids, redistributable=True)


# ------------------------------------------------------------------------------------------------ runs and bundles

def _run(inputs, out, **kwargs):
    c = api.RunConfig(**inputs, results_dir=out, n_starts=3, n_jobs=1, loss_type=0, method="scipy-slsqp", tol=1e-10,
                      maxiter=20000, plots=False, fit_analysis=False, report=False, **{**MIN, **kwargs})
    return c, api.run(c, quiet=True)


@pytest.fixture(scope="module")
def fits(tmp_path_factory, example):
    """The example fitted as it is, and from log2 values, seconds and hours, names with an id table and a network whose
    terms allow no redistribution."""
    folder = tmp_path_factory.mktemp("fits")
    plain = _run(example, folder / "plain")
    input1, input3 = _named_inputs()
    cols = _times(input1)
    input1[cols] = np.log2(input1[cols])
    extra = input3.iloc[:1].assign(GeneID="NOPE")
    input3 = pd.concat([input3, extra], ignore_index=True)
    ids = _ids_table(folder / "ids.csv", _rows_for(input1, input3.iloc[:-1]) + [["NOPE", None, "", "unknown", "no such gene"]])
    paths = {"input1": folder / "a.csv", "input3": folder / "b.csv", "ids": ids, "network": folder / "net"}
    _rename_times(input1, lambda t: str(int(t * 60))).to_csv(paths["input1"], index=False)
    _rename_times(input3, lambda t: repr(t / 60)).to_csv(paths["input3"], index=False)
    edges = example_tables()[2]
    edges.to_csv(folder / "input4.csv", index=False)
    convert_input4(folder / "input4.csv", paths["network"])
    declared = _run(paths, folder / "declared", time_unit={"input1": "s", "input3": "h"},
                    value_type={"input1": "log2_fc", "input3": "linear_fc"})
    return plain, declared


def test_declared_forms_of_one_data_set_give_one_fit(fits):
    (a, ra), (b, rb) = fits
    assert ra.accepted and rb.accepted
    x, y = (api.read_results(c.results_dir).sheets for c in (a, b))
    for sheet, labels in (("Alpha Values", ["mRNA", "TF", "target_id", "source_id", "target_gene", "tf_gene"]),
                          ("Beta Values", ["TF", "PSite", "site_id", "tf_gene", "Source"])):
        pd.testing.assert_frame_equal(x[sheet][labels], y[sheet][labels])
        np.testing.assert_allclose(x[sheet].Value, y[sheet].Value, atol=1e-4)
    assert (x["Beta Values"].Value < 0).any() and x["Alpha Values"]["tf_gene"].tolist()[0] == "TFA"
    assert x["Beta Values"].site_id.tolist()[:3] == ["Z9ZZT1", "Z9ZZT1-S-10-phospho", "Z9ZZT1-T-20-phospho"]
    assert [float(c) for c in x["Observed"].columns[1:]] == [5, 15, 30, 60, 90, 120, 180, 240, 360]
    left = pd.read_csv(b.results_dir / "unresolved_entities.csv")
    assert left.to_dict("records") == [{"table": "input3", "input": "NOPE", "status": "unknown", "reason": "no such gene"}]


def test_bundle_carries_the_contract_1_1_record(fits, tmp_path):
    c, _ = fits[0]
    b = make_bundle(c.results_dir, out_dir=tmp_path / "run.tfopt")
    assert check_bundle(b).ok
    m = json.loads((b / "manifest.json").read_text())
    net = m["network_provenance"]
    assert net["storage"] == "copy" and net["manifest"] == "provenance/network/manifest.json"
    for name, digest in net["files_sha256"].items():
        assert hashlib.sha256((b / "provenance/network" / name).read_bytes()).hexdigest() == digest
    assert m["time"]["input1"]["times_min"][:4] == [0, 1, 2, 5] and "negative" in m["weight_signs"]["beta"]
    assert m["identifiers"] == {"scheme": "ptmweave", "unresolved": []}
    # every start, in the order of the workbook's rows; the first rank is the workbook's fit
    starts = np.load(b / "provenance/General/multistart_params.npz")
    summary = pd.read_csv(b / "provenance/General/multistart_summary.csv").set_index("rank")
    book = pd.read_excel(b / "provenance/tfopt_results.xlsx", sheet_name=None)
    weights = np.r_[book["Alpha Values"].Value, book["Beta Values"].Value]
    assert starts["params"].shape == (3, len(weights)) and sorted(summary.index) == [1, 2, 3]
    best = list(starts["start_id"]).index(summary.start_id[1])
    np.testing.assert_allclose(starts["params"][best], weights, rtol=0, atol=1e-12)
    n_alpha = len(book["Alpha Values"])
    assert (starts["params"][:, n_alpha:] < 0).any(axis=1).all()        # negative betas kept in every start
    meta = book["Metadata"].set_index("key").value
    assert meta["tool"] == "TFOpt" and meta["network_input_sha256"] == net["input_sha256"]
    edges = pd.read_parquet(b / "tables/edge_weights.parquet")
    assert edges.network_sign.eq(0).all() and edges.target_id.equals(edges.mrna)


def test_network_without_redistribution_is_referenced(fits, tmp_path):
    c, _ = fits[1]
    b = make_bundle(c.results_dir, out_dir=tmp_path / "run.tfopt", zip=True)
    rep = check_bundle(b)
    assert rep.ok, rep.errors
    folder, m = tmp_path / "run.tfopt", rep.manifest
    assert m["network_provenance"]["storage"] == "reference" and m["network_provenance"]["manifest"] is None
    assert m["network_provenance"]["input_sha256"] and "network_by_reference" in [w["code"] for w in m["warnings"]]
    assert not (folder / "provenance/network").exists() and not (folder / "provenance/inputs/input4.csv").exists()
    assert {i["name"]: i["copied"] for i in m["inputs"]} == {"input1": True, "input3": True, "input4": False}
    assert {i["name"]: i["copied"] for i in m["source_inputs"]} == {"input1": True, "input3": True, "ids": True}
    assert m["identifiers"]["unresolved"] == [{"table": "input3", "input": "NOPE", "status": "unknown",
                                               "reason": "no such gene"}]
    assert m["values"]["input1"]["value_type"] == "log2_fc" and m["time"]["input3"]["time_unit"] == "h"


def test_an_edited_network_is_not_copied(fits, tmp_path, example):
    c, _ = fits[0]
    rc = json.loads((c.results_dir / "run_config.json").read_text())
    run = shutil.copytree(c.results_dir, tmp_path / "results")
    rc["config"]["network"] = str(shutil.copytree(example["network"], tmp_path / "net"))
    (run / "run_config.json").write_text(json.dumps(rc))
    (tmp_path / "net/manifest.json").write_text("{}")
    b = make_bundle(run, out_dir=tmp_path / "run.tfopt")
    m = json.loads((b / "manifest.json").read_text())
    assert m["network_provenance"]["storage"] == "reference" and "network_not_copied" in [w["code"] for w in m["warnings"]]
    del rc["network_provenance"]
    (run / "run_config.json").write_text(json.dumps(rc))
    with pytest.raises(ValueError, match="TFOpt 0.2 or earlier"):
        make_bundle(run, out_dir=tmp_path / "old.tfopt")


def test_ptmweaves_example_network_is_fitted(tmp_path):
    """A one-edge fit on ptmweave's own network: TFC (Q9ZZC3) regulates SUBB (Q9ZZB2), whatever the edge's sign."""
    times = ["0", "10", "30", "60"]
    tf, site = np.array([1.0, 1.4, 2.0, 1.1]), np.array([1.0, 3.0, 2.5, 0.8])
    pd.DataFrame([["Q9ZZC3", "", *tf], ["Q9ZZC3", "S_20", *site]], columns=["GeneID", "Psite", *times]).to_csv(
        tmp_path / "input1.csv", index=False)
    pd.DataFrame([["Q9ZZB2", *(1.25 * tf - 0.25 * site)]], columns=["GeneID", *times]).to_csv(
        tmp_path / "input3.csv", index=False)
    c, r = _run({"input1": tmp_path / "input1.csv", "input3": tmp_path / "input3.csv", "network": NET}, tmp_path / "r")
    sheets = api.read_results(c.results_dir).sheets
    assert r.accepted and sheets["Alpha Values"][["mRNA", "TF"]].values.tolist() == [["Q9ZZB2", "Q9ZZC3"]]
    np.testing.assert_allclose(sheets["Beta Values"].Value, [1.25, -0.25], atol=1e-4)
    m = check_bundle(r.bundle).manifest
    assert m["network_provenance"]["edges_left_out"]["phosphatase"] == 1
    assert m["network_provenance"]["licences"]["non_commercial"] is True


def test_command_line_converters(tmp_path, capsys):
    from tfopt.cli import main
    input1, input3 = _named_inputs()
    input1.to_csv(tmp_path / "input1.csv", index=False)
    input3.to_csv(tmp_path / "input3.csv", index=False)
    assert main(["ids-input", "--input1", str(tmp_path / "input1.csv"), "--input3", str(tmp_path / "input3.csv"),
                 "--out", str(tmp_path / "ids_input.csv")]) == 0
    table = pd.read_csv(tmp_path / "ids_input.csv", dtype=str, keep_default_na=False)
    assert list(table.columns) == ["key", "protein", "residue", "position", "ptm"]
    assert table[table.key == "TFA|S_10"].values.tolist() == [["TFA|S_10", "TFA", "S", "10", "phospho"]]
    assert "ptmweave map" in capsys.readouterr().out
    edges = tmp_path / "input4.csv"
    edges.write_text("Source,Target\nZ9ZZT1,Z9ZZG1\n")
    assert main(["convert-input4", str(edges), "--out", str(tmp_path / "net")]) == 0
    assert main(["convert-input4", str(edges), "--out", str(tmp_path / "net")]) == 2          # never overwrites
    config = tmp_path / "config.toml"
    config.write_text('[paths]\ndata_dir = "."\n[tfopt]\nnetwork = "net"\ntime_unit = "min"\nvalue_type = "linear_fc"\n')
    assert main(["run", "--config", str(config)]) == 2 and "ptmweave map --key" in capsys.readouterr().err
    assert main(["run", "--config", str(config), "--input4", str(edges)]) == 2
    assert "convert-input4" in capsys.readouterr().err


def test_true_beta_is_keyed_by_accession():
    assert set(TRUE_BETA) == {"Z9ZZT1", "Z9ZZT2", "Z9ZZT3"}
