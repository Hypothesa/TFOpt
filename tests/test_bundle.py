"""Run bundles (as KinOpt 0.11): round trip, hashes, tampering, the contract (manifest schema and tables.json).

Every bundle here is made from a fresh run of the synthetic example project (tfopt.examples); no real data.
"""
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from tfopt.bundle import (CONTRACT_DIR, SUPPORTED_SCHEMAS, check_bundle, load_contract, make_bundle,  # noqa: E402
                          validate_manifest)

ROOT = Path(__file__).resolve().parents[1]
RNA = [5, 15, 30, 60, 90, 120, 180, 240, 360]  # the example's mRNA times
DTYPE = {"string": "string", "int64": "int64", "float64": "double", "bool": "bool"}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    from tfopt import api
    from tfopt.examples import write_example
    cfg = api.load_config(write_example(tmp_path_factory.mktemp("bundle_run"), n_starts=2), plots=False,
                          fit_analysis=False, report=False, n_jobs=1)
    result = api.run(cfg, quiet=True)
    return cfg, result


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _manifest(bundle):
    return json.loads((Path(bundle) / "manifest.json").read_text())


def _rewrite(bundle, rel, table):
    """Replace a table and update its manifest entry, so only the contract check can notice the change."""
    path = Path(bundle) / rel
    pq.write_table(table, path)
    m = _manifest(bundle)
    for f in m["files"]:
        if f["path"] == rel:
            f["sha256"], f["bytes"] = _sha(path), path.stat().st_size
    (Path(bundle) / "manifest.json").write_text(json.dumps(m, indent=2))


def test_round_trip(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    rep = check_bundle(b)
    assert rep.ok, rep.errors
    m = _manifest(b)
    assert m["bundle_schema"] == "1.2" and m["producer"]["tfopt_version"] and m["bundle_id"].startswith("tfopt-")
    assert m["config"]["prediction_transform"] == "clip" and m["seeds"]["start_seed"] == 0
    assert m["seeds"]["base_seed"] == 123 and m["seeds"]["starts"] == [123, 124]
    assert {i["name"]: i["sha256"] for i in m["inputs"]} == {
        **{n: _sha(cfg.results_dir / "inputs" / f"{n}.csv") for n in ("input1", "input3", "input4")}}
    assert {i["name"]: i["sha256"] for i in m["source_inputs"]} == {n: _sha(getattr(cfg, n)) for n in ("input1", "input3")}
    assert all(i["copied"] for i in m["inputs"] + m["source_inputs"]) and m["missing"] == [] and m["skipped"] == []
    # the tables carry the workbook's numbers
    wb = pd.read_excel(cfg.workbook, sheet_name=None)
    edges = pd.read_parquet(b / "tables" / "edge_weights.parquet")
    np.testing.assert_array_equal(edges["alpha"].to_numpy(), wb["Alpha Values"]["Value"].to_numpy())
    assert list(edges["mrna"]) == list(wb["Alpha Values"]["mRNA"]) and list(edges["tf"]) == list(wb["Alpha Values"]["TF"])
    reg = pd.read_parquet(b / "tables" / "regulator_weights.parquet")
    np.testing.assert_array_equal(reg["beta"].to_numpy(), wb["Beta Values"]["Value"].to_numpy())
    assert reg["component"].isna().sum() == wb["Beta Values"]["PSite"].isna().sum() == 3  # null, never 0 or ""
    assert list(reg["source"]) == list(wb["Beta Values"]["Source"])
    assert set(reg.loc[reg["component"].isna(), "source"]) == {"protein", "mrna"}
    est = pd.read_parquet(b / "tables" / "estimated.parquet")
    assert len(est) == 4 * len(RNA) and sorted(est["time"].unique()) == RNA
    recon = pd.read_parquet(b / "tables" / "reconstruction.parquet")
    assert recon["reproduced"].all() and len(recon) == 4
    kkt = pd.read_parquet(b / "tables" / "kkt_conditions.parquet")
    assert len(kkt) == 4 and kkt["source"].notna().all()
    ms = pd.read_parquet(b / "tables" / "multistart.parquet")
    assert ms["selected"].sum() == 1 and int(ms.loc[ms["selected"], "start"].iloc[0]) == m["selected_start"]
    # the selected start's parameter vector holds the workbook's α and β at the labelled positions
    params = np.load(b / "arrays" / "multistart_params.npy")
    long = pd.read_parquet(b / "tables" / "multistart_parameters.parquet")
    sel = long[long["start"] == m["selected_start"]]
    row = params[list(ms["start"]).index(m["selected_start"])]
    np.testing.assert_array_equal(row[sel["index"].to_numpy()], sel["value"].to_numpy())
    np.testing.assert_allclose(sel.loc[sel["parameter"] == "alpha", "value"].to_numpy(),
                               wb["Alpha Values"]["Value"].to_numpy(), atol=1e-12)
    series = pd.read_parquet(b / "resim" / "tf_series.parquet")
    assert set(series["tf"]) == {"Z9ZZT1", "Z9ZZT2", "Z9ZZT3"} and series["value"].notna().all()


def test_zip_round_trip(results, tmp_path):
    cfg, _ = results
    z = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt", zip=True)
    assert z.suffixes[-2:] == [".tfopt", ".zip"] and zipfile.is_zipfile(z)
    rep = check_bundle(z)
    assert rep.ok, rep.errors
    assert check_bundle(tmp_path / "run.tfopt").ok  # the folder is kept and checks ok too


def test_manifest_validates_and_every_file_is_hashed(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    m = _manifest(b)
    assert validate_manifest(m, load_contract()["manifest_schema"]) == []
    on_disk = {p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()} - {"manifest.json"}
    assert {f["path"] for f in m["files"]} == on_disk
    for f in m["files"]:
        assert f["sha256"] == _sha(b / f["path"]) and f["bytes"] == (b / f["path"]).stat().st_size, f["path"]


def test_every_table_matches_tables_json(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    contract = load_contract()
    m = _manifest(b)
    tables = {f["table"]: f for f in m["files"] if f["kind"] == "table"}
    assert set(tables) == set(contract["tables"])
    for name, spec in contract["tables"].items():
        schema = pq.read_schema(b / tables[name]["path"])
        assert tables[name]["path"] == f"tables/{name}.parquet"
        for col in spec["columns"]:
            assert col["name"] in schema.names, (name, col["name"])
            assert str(schema.field(col["name"]).type) == DTYPE[col["dtype"]], (name, col["name"])
        assert tables[name]["rows"] > 0 or name == "constraint_checks", name


def test_tampered_file_is_detected(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    target = b / "tables" / "edge_weights.parquet"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0xFF
    target.write_bytes(bytes(data))
    rep = check_bundle(b)
    assert not rep.ok and any("edge_weights.parquet" in e and "sha256" in e for e in rep.errors)


def test_tampered_input_copy_is_detected(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    (b / "provenance" / "inputs" / "input4.csv").write_text("Source,Target\nTFX,G1\n")
    errors = check_bundle(b).errors
    assert any("input4" in e for e in errors)


def test_unlisted_and_missing_files_are_detected(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    (b / "tables" / "extra.parquet").write_bytes(b"x")
    (b / "tables" / "metrics.parquet").unlink()
    errors = check_bundle(b).errors
    assert any("extra.parquet" in e and "not listed" in e for e in errors)
    assert any("metrics.parquet" in e and "missing" in e for e in errors)


def test_absent_table_must_be_declared_missing(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    (b / "tables" / "knockout_effects.parquet").unlink()
    m = _manifest(b)
    m["files"] = [f for f in m["files"] if f["path"] != "tables/knockout_effects.parquet"]
    (b / "manifest.json").write_text(json.dumps(m))
    assert any("knockout_effects" in e and "manifest.missing" in e for e in check_bundle(b).errors)
    m["missing"].append({"item": "table knockout_effects", "reason": "test"})
    (b / "manifest.json").write_text(json.dumps(m))
    assert check_bundle(b).ok


def test_wrong_column_is_detected(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")
    edges = pq.read_table(b / "tables" / "edge_weights.parquet")
    edges = edges.rename_columns(["kinase" if c == "tf" else c for c in edges.column_names])
    _rewrite(b, "tables/edge_weights.parquet", edges)
    errors = check_bundle(b).errors
    assert errors == ["table edge_weights: column tf is missing"], errors
    # a retyped column and nulls in a non-nullable column are errors too
    reg = pq.read_table(b / "tables" / "regulator_weights.parquet")
    reg = reg.set_column(reg.schema.get_field_index("beta"), "beta", pa.array(["x"] * reg.num_rows))
    _rewrite(b, "tables/regulator_weights.parquet", reg)
    assert any("regulator_weights: column beta has dtype string" in e for e in check_bundle(b).errors)
    ms = pq.read_table(b / "tables" / "metrics.parquet")
    ms = ms.set_column(0, "metric", pa.array([None] * ms.num_rows, type=pa.string()))
    _rewrite(b, "tables/metrics.parquet", ms)
    assert any("metrics: column metric has nulls" in e for e in check_bundle(b).errors)


def test_manifest_schema_check():
    contract = load_contract("1.0")  # 1.0 is frozen and still checked; the minimal manifest is one
    good = json.loads((Path(__file__).parent / "data" / "bundle_manifest_minimal.json").read_text())
    assert validate_manifest(good, contract["manifest_schema"]) == []
    bad = dict(good)
    del bad["producer"]
    bad["bundle_schema"] = 1
    bad["inputs"] = [dict(good["inputs"][0], name="input2")]
    errors = validate_manifest(bad, contract["manifest_schema"])
    assert any("producer" in e for e in errors) and any("bundle_schema" in e for e in errors)
    assert any("input2" in e for e in errors)


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_an_older_reader_still_reads_a_1_2_bundle(results, tmp_path, version):
    """A minor version only adds: tfopt-vis checks a newer minor against its older contract with the version replaced."""
    m = _manifest(make_bundle(results[0].results_dir, out_dir=tmp_path / "b.tfopt"))
    old, new = load_contract(version), load_contract("1.2")
    assert validate_manifest(dict(m, bundle_schema=version), old["manifest_schema"]) == []
    for group in ("tables", "resim"):
        for name, spec in old[group].items():
            now = {c["name"]: c for c in new[group][name]["columns"]}
            for col in spec["columns"]:
                assert (now[col["name"]]["dtype"], now[col["name"]].get("nullable")) == (col["dtype"], col.get("nullable")), \
                    (name, col["name"])


def test_large_inputs_are_referenced_not_copied(results, tmp_path):
    cfg, _ = results
    b = make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt", max_input_bytes=10)
    m = _manifest(b)
    assert all(i["copied"] is False and "path" not in i for i in m["inputs"] + m["source_inputs"])
    assert not (b / "provenance" / "inputs").exists()
    assert {i["name"]: i["sha256"] for i in m["inputs"]}["input1"] == \
        _sha(cfg.results_dir / "inputs" / "input1.csv")
    assert sum(w["code"] == "input_not_copied" for w in m["warnings"]) == 5
    rep = check_bundle(b)
    assert rep.ok, rep.errors
    assert sum("referenced by sha256" in w for w in rep.warnings) == 5


def test_changed_inputs_leave_the_analyses_out(results, tmp_path):
    """Analyses need the inputs the run used: changed inputs are referenced, and the analyses listed missing."""
    import shutil
    cfg, _ = results
    run = tmp_path / "results"
    shutil.copytree(cfg.results_dir, run, ignore=shutil.ignore_patterns("*.tfopt.zip"))
    rc = json.loads((run / "run_config.json").read_text())
    for item in rc["inputs"]:
        item["path"] = str(tmp_path / "gone" / Path(item["path"]).name)
    (run / "run_config.json").write_text(json.dumps(rc))
    b = make_bundle(run, out_dir=tmp_path / "run.tfopt")
    m = _manifest(b)
    items = {x["item"] for x in m["missing"]}
    assert {"resim", "table knockout_effects", "table tf_activity", "table reconstruction"} <= items
    assert not (b / "resim").exists() and (b / "tables" / "edge_weights.parquet").exists()
    assert check_bundle(b).ok


def test_published_contract_matches_the_packaged_one():
    for version in SUPPORTED_SCHEMAS:
        for name in ("manifest.schema.json", "tables.json"):
            assert (ROOT / "contracts" / "tfopt" / version / name).read_text() == \
                (CONTRACT_DIR.parent / version / name).read_text(), (version, name)


def test_reading_does_not_modify_results(results, tmp_path):
    cfg, _ = results
    before = {p: _sha(p) for p in Path(cfg.results_dir).rglob("*") if p.is_file()}
    make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt", zip=True)
    after = {p: _sha(p) for p in Path(cfg.results_dir).rglob("*") if p.is_file()}
    assert before == after


def test_existing_bundle_folder_is_not_overwritten(results, tmp_path):
    cfg, _ = results
    (tmp_path / "run.tfopt").mkdir()
    with pytest.raises(FileExistsError):
        make_bundle(cfg.results_dir, out_dir=tmp_path / "run.tfopt")


def test_every_run_writes_a_bundle(results):
    cfg, result = results
    bundle = cfg.results_dir / f"{cfg.results_dir.name}.tfopt.zip"
    assert result.bundle == bundle and bundle.exists()
    assert not (cfg.results_dir / f"{cfg.results_dir.name}.tfopt").exists()
    rep = check_bundle(bundle)
    assert rep.ok, rep.errors


def test_cli_bundle_and_check(results, tmp_path, capsys):
    from tfopt.cli import main
    cfg, _ = results
    out = tmp_path / "cli.tfopt"
    assert main(["bundle", str(cfg.results_dir), "--out", str(out)]) == 0
    assert main(["bundle", "--check", str(out)]) == 0
    assert "ok" in capsys.readouterr().out
    (out / "tables" / "metrics.parquet").write_bytes(b"changed")
    assert main(["bundle", "--check", str(out)]) == 1


def test_contract_is_generated_by_the_tool_and_documented():
    spec = importlib.util.spec_from_file_location("build_contract", ROOT / "tools" / "build_contract.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    assert json.loads((CONTRACT_DIR / "tables.json").read_text()) == bc.TABLES_JSON
    assert json.loads((CONTRACT_DIR / "manifest.schema.json").read_text()) == bc.MANIFEST_SCHEMA
    page = (ROOT / "docs" / "Documentation" / "bundle.md").read_text()
    generated = page[page.index(bc.BEGIN) + len(bc.BEGIN):page.index(bc.END)]
    assert generated.strip() == bc.tables_markdown(load_contract()).strip(), "run tools/build_contract.py"


def _texts(bundle):
    """Every JSON, CSV and log file of a bundle, and the parts of its workbooks, as text."""
    for path in sorted(p for p in Path(bundle).rglob("*") if p.is_file()):
        if path.suffix == ".xlsx":
            with zipfile.ZipFile(path) as z:
                yield path, "".join(z.read(n).decode("utf-8", "replace") for n in z.namelist())
        else:
            yield path, path.read_bytes().decode("utf-8", "replace")


@pytest.mark.parametrize("separate", [False, True], ids=["study", "separate files"])
def test_a_bundle_names_no_folder_of_the_users_computer(tmp_path, monkeypatch, separate):
    """The same input in two places: no absolute path in either bundle, and the same configuration hash. The results
    folder keeps the paths, which the analyses need."""
    from tfopt import api
    from tfopt.examples import write_example, write_example_study
    manifests = []
    for user in ("user_one", "user_two"):
        folder = tmp_path / user / "private" / "example"
        if separate:
            cfg = api.load_config(write_example(folder, n_starts=1), plots=False, fit_analysis=False, report=False, n_jobs=1)
        else:
            write_example_study(folder)
            monkeypatch.chdir(folder.parent)  # a relative study folder, as on the command line
            cfg = api.load_study("example", n_starts=1, plots=False, fit_analysis=False, report=False, n_jobs=1)
        result = api.run(cfg, quiet=True)
        assert user in (cfg.results_dir / "run_config.json").read_text()
        # made after the run, so the log has its last lines, which name the results folder
        for bundle in (result.bundle, make_bundle(cfg.results_dir, out_dir=tmp_path / f"{user}_b.tfopt")):
            target = tmp_path / f"{user}_read"
            if str(bundle).endswith(".zip"):
                with zipfile.ZipFile(bundle) as z:
                    z.extractall(target)
                bundle = next(target.iterdir())
            assert check_bundle(bundle).ok
            for path, text in _texts(bundle):
                assert user not in text and str(tmp_path) not in text, path
        manifests.append(_manifest(bundle))
    one, two = (m["config"] for m in manifests)
    assert one == two and manifests[0]["config_sha256"] == manifests[1]["config_sha256"]
    if separate:
        assert (one["input1"], one["network"], one["results_dir"]) == ("data/input1.csv", "data/network", "results")
    else:
        assert (one["study"], one["results_dir"]) == (".", "results_tfopt")
    assert all(i["copied"] for m in manifests for i in m["inputs"] + m["source_inputs"])


def test_a_path_outside_the_study_is_recorded_by_name_only(tmp_path):
    from tfopt.bundle.build import _log_with_shared_paths, _record_with_shared_paths, _shared_paths
    study = tmp_path / "study"
    study.mkdir()
    rc = {"config": {"study": str(study), "results_dir": str(tmp_path / "elsewhere" / "out"), "ids": None, "method": "x"},
          "inputs": [{"name": "data_source", "path": str(study / "data.xlsx")}], "network_folder": str(study / "network")}
    shared = _shared_paths(rc)
    public = _record_with_shared_paths(rc, shared)
    assert public["config"] == {"study": ".", "results_dir": "out", "ids": None, "method": "x"}
    assert public["inputs"][0]["path"] == "data.xlsx" and public["network_folder"] == "network"
    assert _log_with_shared_paths(f"read {study}/data.xlsx, wrote {tmp_path}/elsewhere/out", shared) == "read data.xlsx, wrote out"
    assert rc["config"]["study"] == str(study)  # the run's own record is not changed
