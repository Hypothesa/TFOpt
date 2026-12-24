"""A study layer read from a ptmcurve bundle: its raw observations (``used = true``), never the smooth curve, by the rules
of PhosKinTime's study/sources.py read_ptmcurve (formats 2 and 3). Invented data only."""
import json

import numpy as np
import pandas as pd
import pytest

from tfopt import api
from tfopt.examples import write_example_study
from tfopt.processing.study import StudyError, prepare_study

FAST = dict(plots=False, fit_analysis=False, report=False, bundle=False)


@pytest.fixture
def study(tmp_path):
    return write_example_study(tmp_path / "s", n_starts=2)


def _times(frame):
    return [c for c in frame.columns if str(c).replace(".", "", 1).isdigit()]


def _long(sheet):
    """The phospho sheet as ptmcurve's observations.csv (format 3: ptm_id and protein per row)."""
    rows = []
    for k, r in enumerate(sheet.to_dict("records")):
        pid = f"{r['protein']}-{r['residue']}-{int(r['position'])}-phospho"
        for t in _times(sheet):
            rows.append({"site_id": f"S{k}", "condition": "", "replicate": "r1", "time": float(t), "value": r[t], "sigma": "", "used": "true", "tech_replicate": "", "ptm_id": pid,
                         "protein": r["protein"], "gene": "", "residue": r["residue"], "position": int(r["position"]),
                         "ptm": "phospho"})
    return pd.DataFrame(rows)


def _to_bundle(study, transform=None, value_type="linear_fc", statistics=None, fmt=3):
    """Move the phospho sheet of the study into a ptmcurve bundle; returns the bundle folder."""
    book = pd.read_excel(study / "data.xlsx", sheet_name=None)
    sheet = book.pop("phospho")
    book["meta"] = book["meta"][book["meta"]["sheet"] != "phospho"]
    with pd.ExcelWriter(study / "data.xlsx") as w:
        for name, frame in book.items():
            frame.to_excel(w, sheet_name=name, index=False)
    obs = _long(sheet.rename(columns=str))
    if transform is not None:
        obs["value"] = transform(obs["value"])
    if fmt == 2:
        obs["site_id"] = obs["ptm_id"]
        obs = obs[["site_id", "condition", "replicate", "time", "value", "sigma", "used", "tech_replicate"]]
    folder = study / "ptmcurve" / "phospho"
    folder.mkdir(parents=True)
    obs.to_csv(folder / "observations.csv", index=False)
    meta = {"package": "ptmcurve", "version": "0.5.0", "format_version": fmt,
            "dataset": {"time_unit": "min", "value_type": value_type}}
    if statistics is not None:
        meta["statistics"] = statistics
    (folder / "metadata.json").write_text(json.dumps(meta))
    (folder / "curves.csv").write_text("not,read\n1,2\n")  # the smooth curve is never read
    (study / "mechanism.toml").write_text('[[observables]]\nlayer = "mrna"\n[[observables]]\nlayer = "protein"\n'
                                          '[[observables]]\nlayer = "phospho"\nbundle = "ptmcurve/phospho"\n')
    return folder


def _same_input(a, b):
    for name in ("input1", "input3", "input4"):
        x, y = (getattr(p, name).sort_values(list(getattr(p, name).columns[:2])).reset_index(drop=True) for p in (a, b))
        pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-12)
    assert a.ms_time_points == b.ms_time_points and a.time_points == b.time_points


def test_a_bundle_gives_the_input_and_the_fit_of_the_sheet(study, tmp_path):
    ref_study = write_example_study(tmp_path / "ref", n_starts=2)
    ref = prepare_study(ref_study)
    _to_bundle(study)
    p = prepare_study(study)
    _same_input(p, ref)
    assert p.study["layers"]["phospho"]["bundle"] == "ptmcurve/phospho"
    assert p.study["layers"]["phospho"]["ptmcurve"]["curves_read"] is False
    assert "ptmcurve/phospho/observations.csv" in p.study["files_sha256"]
    a, b = (api.run(api.load_study(s, **FAST), quiet=True) for s in (study, ref_study))
    assert a.best_objective == pytest.approx(b.best_objective, rel=1e-10, abs=1e-14)
    wa, wb = (pd.read_excel(r.workbook, sheet_name="Beta Values") for r in (a, b))
    np.testing.assert_allclose(wa["Value"], wb["Value"], atol=1e-8)


def test_log2_intensity_with_a_reference_time_is_converted_as_the_sheet(study, tmp_path):
    ref_study = write_example_study(tmp_path / "ref", n_starts=2)
    book = pd.read_excel(ref_study / "data.xlsx", sheet_name=None)
    times = _times(book["phospho"])
    book["phospho"][times] = np.log2(book["phospho"][times] * 1000.0)
    meta = book["meta"].astype(object)
    meta.loc[meta["sheet"] == "phospho", "value_type"] = "log2_intensity"
    book["meta"] = meta.assign(baseline=[0 if s == "phospho" else None for s in meta["sheet"]])
    with pd.ExcelWriter(ref_study / "data.xlsx") as w:
        for name, frame in book.items():
            frame.to_excel(w, sheet_name=name, index=False)
    ref = prepare_study(ref_study)
    _to_bundle(study, transform=lambda v: np.log2(v * 1000.0), value_type="log2_intensity",
               statistics={"ref_time": 0.0})
    p = prepare_study(study)
    _same_input(p, ref)
    sites = p.input1[p.input1["Psite"] != ""]
    np.testing.assert_allclose(sites["0"], 1.0)


def test_format_2_reads_canonical_site_ids(study, tmp_path):
    ref = prepare_study(write_example_study(tmp_path / "ref", n_starts=2))
    _to_bundle(study, fmt=2)
    _same_input(prepare_study(study), ref)


def test_unused_rows_are_skipped_and_rows_without_an_id_are_listed(study):
    folder = _to_bundle(study)
    obs = pd.read_csv(folder / "observations.csv", dtype=str, keep_default_na=False)
    first = obs["site_id"] == "S0"
    obs.loc[first, "ptm_id"] = ""
    obs.loc[obs["site_id"] == "S1", "value"] = "1e9"
    obs.loc[obs["site_id"] == "S1", "used"] = "false"
    obs.to_csv(folder / "observations.csv", index=False)
    p = prepare_study(study)
    left = p.unresolved
    assert left["status"].tolist() == ["unresolved"] and "no ptm_id in the bundle" in left["reason"].iloc[0]
    assert len(p.input1[p.input1["Psite"] != ""]) == obs["site_id"].nunique() - 2
    rec = p.study["layers"]["phospho"]["ptmcurve"]
    assert rec["rows_used"] == int((obs["used"] == "true").sum()) and rec["site_ids_without_id"] == ["S0"]


def test_a_bundle_that_cannot_be_read_says_why(study):
    folder = _to_bundle(study)
    meta = json.loads((folder / "metadata.json").read_text())
    (folder / "metadata.json").write_text(json.dumps({**meta, "format_version": 9}))
    with pytest.raises(StudyError, match="format_version 9"):
        prepare_study(study)
    (folder / "metadata.json").write_text(json.dumps({**meta, "dataset": {"time_unit": "min"}}))
    with pytest.raises(StudyError, match="no value_type declared"):
        prepare_study(study)
    (folder / "metadata.json").write_text(json.dumps(meta))
    book = pd.read_excel(study / "data.xlsx", sheet_name=None)
    with pd.ExcelWriter(study / "data.xlsx") as w:
        for name, frame in {**book, "phospho": book["protein"]}.items():
            frame.to_excel(w, sheet_name=name, index=False)
    with pytest.raises(StudyError, match="one source per layer"):
        prepare_study(study)
    with pd.ExcelWriter(study / "data.xlsx") as w:
        for name, frame in book.items():
            frame.to_excel(w, sheet_name=name, index=False)
    (study / "mechanism.toml").write_text('[[observables]]\nlayer = "phospho"\nbundle = "ptmcurve/none"\n')
    with pytest.raises(StudyError, match="not found"):
        prepare_study(study)


def test_contrasts_give_each_series_its_reference_time(study):
    folder = _to_bundle(study, transform=lambda v: v * 100.0, value_type="intensity")
    obs = pd.read_csv(folder / "observations.csv", dtype=str, keep_default_na=False)
    times = sorted(pd.to_numeric(obs["time"]).unique())
    ref = {sid: times[k % 2] for k, sid in enumerate(pd.unique(obs["site_id"]))}
    pd.DataFrame([{"site_id": sid, "condition": "", "time": t, "ref_time": ref[sid]} for sid in ref for t in times]) \
        .to_csv(folder / "contrasts.csv", index=False)
    p = prepare_study(study)
    sites = p.input1[p.input1["Psite"] != ""].reset_index(drop=True)
    raw = obs.assign(time=pd.to_numeric(obs["time"]), value=pd.to_numeric(obs["value"]))
    for k, sid in enumerate(ref):
        series = raw[raw["site_id"] == sid].set_index("time")["value"]
        want = (series / series[ref[sid]]).to_numpy()
        row = sites[sites["GeneID"] + "-" + sites["Psite"].str.replace("_", "-") + "-phospho" == obs.loc[
            obs["site_id"] == sid, "ptm_id"].iloc[0]]
        np.testing.assert_allclose(row[[c for c in row.columns if c not in ("GeneID", "Psite")]].to_numpy()[0], want)
    assert p.study["layers"]["phospho"]["baseline"] == {f"{obs.loc[obs['site_id'] == s, 'ptm_id'].iloc[0]}|default": t
                                                          for s, t in ref.items()}


def test_format_2_with_ids_csv_takes_ptmweave_answers(study):
    folder = _to_bundle(study, fmt=2)
    obs = pd.read_csv(folder / "observations.csv", dtype=str, keep_default_na=False)
    real = list(pd.unique(obs["site_id"]))
    names = {sid: f"X{k}" for k, sid in enumerate(real)}
    obs["site_id"] = obs["site_id"].map(names)
    obs.to_csv(folder / "observations.csv", index=False)
    rows = [{"site_id": names[sid], "input": sid.split("-")[0], "id": sid, "status": "ok", "reason": ""} for sid in real]
    rows[0].update(id="", status="residue_mismatch", reason="S at 9999 beyond the sequence")
    rows[1].update(input=rows[1]["input"] + "-2")
    pd.DataFrame(rows).to_csv(folder / "ids.csv", index=False)
    p = prepare_study(study)
    assert sorted(p.unresolved["status"]) == ["isoform", "residue_mismatch"]
    assert len(p.input1[p.input1["Psite"] != ""]) == len(real) - 2
    assert p.study["layers"]["phospho"]["ptmcurve"]["ids_from"] == "ids.csv"
    assert "ptmcurve/phospho/ids.csv" in p.study["files_sha256"]
