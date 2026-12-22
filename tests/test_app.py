"""tfopt-app (as KinOpt's tests/test_app.py): the token check, the loopback binding, path traversal, upload limits
and types, validation of the example, a GUI run identical to ``tfopt.api.run``, the bundle download and cancel.

Only the synthetic example of ``tfopt.examples`` is used; no real data.
"""
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import pytest

from tfopt.app.backend import PathError, Session
from tfopt.app.server import make_server


@pytest.fixture(scope="module")
def example_csv():
    """The example's input files as bytes, by role."""
    from tfopt.examples import example_tables
    return {role: t.to_csv(index=False).encode() for role, t in zip(("input1", "input3"), example_tables())}


@pytest.fixture(scope="module")
def network_zip(tmp_path_factory):
    """The example's network folder as a zip, with one file more that must be ignored."""
    from tfopt.examples import example_inputs
    folder = example_inputs(tmp_path_factory.mktemp("net"))["network"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for p in folder.iterdir():
            z.write(p, f"network/{p.name}")
        z.writestr("network/../../evil.csv", "x")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def declared():
    return {"time_unit": "min", "value_type": "linear_fc"}


@pytest.fixture()
def server(tmp_path):
    session = Session(tmp_path / "work", max_upload_bytes=16384)
    httpd = make_server(session, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield session, base
    httpd.shutdown()
    httpd.server_close()


def _req(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _api(base, session, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    return _req(base + path, data=data, headers={"X-TFOpt-Token": session.token,
                                                 "Content-Type": "application/json"})


def _wait(session, run_id, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        st = session.status(run_id)
        if st["state"] in ("done", "failed", "cancelled"):
            return st
        time.sleep(0.5)
    raise TimeoutError(session.status(run_id))


# --------------------------------------------------------------------------------------- server and token

def test_binds_loopback_on_a_free_port_and_serves_the_page(server):
    session, base = server
    assert base.startswith("http://127.0.0.1:") and not base.endswith(":0")
    assert len(session.token) >= 32
    code, html = _req(base + f"/?token={session.token}")
    assert code == 200 and b"<title>TFOpt app</title>" in html
    assert b"__TOKEN__" not in html and b"__TFOPT_VERSION__" not in html
    for name in ("app.js", "app.css"):
        assert _req(base + f"/static/{name}?token={session.token}")[0] == 200


def test_requests_without_the_token_are_rejected(server):
    session, base = server
    for path in ("/", "/static/app.js", "/api/state", "/api/results?run=x", "/api/bundle?run=x"):
        assert _req(base + path)[0] == 403
        assert _req(base + path + ("&" if "?" in path else "?") + "token=wrong")[0] == 403
        assert _req(base + path, headers={"X-TFOpt-Token": "x" * len(session.token)})[0] == 403
    assert _api(base, session, "/api/state")[0] == 200
    for path in ("/api/upload?role=input1&filename=a.csv", "/api/example", "/api/validate", "/api/run",
                 "/api/run/cancel"):
        assert _req(base + path, data=b"x", method="POST")[0] == 403
    assert not (session.workdir / "inputs").exists() and not (session.workdir / "example").exists()
    # the Host header must name the loopback address (DNS rebinding)
    assert _req(base + "/api/state", headers={"X-TFOpt-Token": session.token, "Host": "evil.example"})[0] == 403


def test_state_lists_defaults_without_declarations(server):
    session, base = server
    code, body = _api(base, session, "/api/state")
    d = json.loads(body)["defaults"]
    assert code == 200 and d["required"] == ["time_unit", "value_type"]
    assert d["values"]["time_unit"] == d["values"]["value_type"] == d["values"]["baseline"] == ""
    assert d["values"]["time_points"] == [] and d["values"]["ms_time_points"] == []
    assert d["choices"]["loss_type"] == list(range(7)) and "scipy-slsqp" in d["choices"]["method"]
    assert not {"input1", "input3", "input4", "network", "ids", "results_dir", "out_file", "bundle"} & set(d["values"])


# ------------------------------------------------------------------------------------- uploads and paths

def test_path_traversal_is_rejected(server, tmp_path, declared):
    session, base = server
    with pytest.raises(PathError):
        session.resolve("../outside.csv")
    with pytest.raises(PathError):
        session.resolve("/etc/passwd")
    code, _ = _api(base, session, "/api/validate", {"inputs": {"input1": "../../etc/passwd"},
                                                     "settings": declared})
    assert code == 400
    code, _ = _req(base + f"/api/bundle?run=../..&token={session.token}")
    assert code in (400, 404)
    code, _ = _req(base + "/api/upload?role=../../evil&filename=a.csv", data=b"GeneID\n",
                   headers={"X-TFOpt-Token": session.token}, method="POST")
    assert code == 400
    code, _ = _req(base + "/api/upload?role=input1&filename=../../evil.csv", data=b"GeneID\n",
                   headers={"X-TFOpt-Token": session.token}, method="POST")
    assert code == 200 and (session.workdir / "inputs" / "input1.csv").exists()  # the name is never used as a path
    assert not any(p.name.startswith("evil") for p in tmp_path.rglob("*"))


def test_upload_size_limit_and_file_types(server, example_csv, network_zip):
    session, base = server
    h = {"X-TFOpt-Token": session.token}
    code, _ = _req(base + "/api/upload?role=input1&filename=big.csv", data=b"x" * 20000, headers=h, method="POST")
    assert code == 413
    assert not (session.workdir / "inputs" / "input1.csv").exists()
    for role, name in (("input1", "tool.exe"), ("input3", "x.toml"), ("network", "x.csv"), ("ids", "x.txt"), ("config", "c.csv")):
        code, _ = _req(base + f"/api/upload?role={role}&filename={name}", data=b"x", headers=h, method="POST")
        assert code == 415, (role, name)
    assert not (session.workdir / "inputs").exists()
    code, body = _req(base + "/api/upload?role=network&filename=n.zip", data=b"no zip", headers=h, method="POST")
    assert code == 400 and b"not a readable ptmweave network" in body
    assert not list((session.workdir / "inputs").iterdir())
    code, body = _req(base + "/api/upload?role=network&filename=n.zip", data=network_zip, headers=h, method="POST")
    assert code == 200 and json.loads(body)["path"] == "inputs/network"
    assert sorted(p.name for p in (session.workdir / "inputs/network").iterdir()) == \
        ["edges.parquet", "manifest.json", "nodes.parquet"]
    assert not list(session.workdir.parent.rglob("evil.csv"))
    for role in ("input1", "input3"):
        code, body = _req(base + f"/api/upload?role={role}&filename=ok.csv", data=example_csv[role], headers=h,
                          method="POST")
        assert code == 200 and json.loads(body)["path"] == f"inputs/{role}.csv"
    assert session.files() == ["inputs/input1.csv", "inputs/input3.csv", "inputs/network"]


def test_config_upload_sets_the_declarations(server):
    session, base = server
    from tfopt.examples import write_example
    h = {"X-TFOpt-Token": session.token}
    cfg = write_example(session.workdir.parent / "proj", n_starts=3).read_bytes()
    code, body = _req(base + "/api/upload?role=config&filename=config.toml", data=cfg, headers=h, method="POST")
    settings = json.loads(body)["settings"]
    assert code == 200 and settings["time_unit"] == "min" and settings["value_type"] == "linear_fc"
    assert settings["n_starts"] == 3 and settings["n_jobs"] == 1 and not {"input1", "results_dir"} & set(settings)
    code, body = _req(base + "/api/upload?role=config&filename=config.toml", data=b"[tfopt]\nn_starts = 2\n",
                      headers=h, method="POST")
    assert code == 400 and b"time_unit" in body
    assert not (session.workdir / "inputs" / "config.toml").exists()


def test_settings_cannot_redirect_outputs_and_need_the_declarations(server, declared):
    session, _ = server
    for bad in ({"results_dir": "/tmp/elsewhere"}, {"out_file": "../x.xlsx"}, {"input1": "/etc/passwd"}, {"network": "/etc"},
                {"copy_to_ode_data_dir": "/tmp"}, {"bundle": False}):
        with pytest.raises(ValueError):
            session.run_config({**declared, **bad})
    with pytest.raises(ValueError, match="nothing is assumed"):
        session.run_config({"n_starts": 2})
    with pytest.raises(ValueError):
        session.run_config({**declared, "n_starts": "2"})
    with pytest.raises(ValueError):
        session.run_config({**declared, "bogus": 1})
    cfg = session.run_config({**declared, "lower_bound": -4, "tol": 0}, run_id="r1")  # JSON from JavaScript
    assert isinstance(cfg.lower_bound, float) and isinstance(cfg.tol, float)
    assert cfg.results_dir == session.workdir / "runs" / "r1" and cfg.input1 == session.workdir / "inputs/input1.csv"


# ------------------------------------------------------------------------------------------- validation

def test_example_validates_through_the_backend_and_the_server(server):
    session, base = server
    code, body = _api(base, session, "/api/example", {"files": True})
    ex = json.loads(body)
    assert code == 200 and sorted(ex["files"]) == ["input1", "input3", "network"]
    rep = session.validate(ex["files"], ex["settings"])
    assert rep["ok"], rep["checks"]
    cov = rep["coverage"]
    assert (cov["targets_used"], cov["tfs_protein"], cov["tfs_mrna"], cov["tfs_excluded"], cov["edges_used"]) == \
        (4, 2, 1, 1, 7)
    assert rep["skipped"]["rows"] == [["Z9ZZT4", "Z9ZZG4", "TF has no input1 or input3 series"]]
    code, body = _api(base, session, "/api/validate", {"inputs": ex["files"], "settings": ex["settings"]})
    assert code == 200 and json.loads(body) == rep
    # a grid that does not match the files is an error, and a run is refused
    wrong = {**ex["settings"], "time_points": [5, 15, 30]}
    assert not session.validate(ex["files"], wrong)["ok"]
    with pytest.raises(ValueError, match="fail validation"):
        session.start_run(wrong, ex["files"])
    assert not (session.workdir / "runs").exists() or not any((session.workdir / "runs").iterdir())


# ------------------------------------------------------------------------------------------------- runs

def test_gui_backend_and_api_give_identical_results(tmp_path, capfd):
    from tfopt import api
    from tfopt.examples import write_example
    overrides = {"n_starts": 2, "n_jobs": 1, "plots": False, "fit_analysis": False, "report": False}

    session = Session(tmp_path / "gui", max_upload_bytes=1 << 20)
    ex = json.loads(json.dumps(session.use_example_files()))  # as the browser gets it
    settings = {**ex["settings"], **overrides}
    capfd.readouterr()
    run_id = session.start_run(settings, ex["files"])
    st = _wait(session, run_id)
    assert st["state"] == "done", st
    out, err = capfd.readouterr()  # the run's console output goes to its folder, not to tfopt-app's terminal
    assert " - INFO - " not in out + err

    cfg = api.load_config(write_example(tmp_path / "cli"), results_dir=tmp_path / "cli" / "results", **overrides)
    ref = api.run(cfg, quiet=True)
    assert st["best"] == ref.best_objective and st["selected_start"] == ref.selected_start
    assert st["success"] == ref.success and st["accepted"] == ref.accepted

    gui = pd.read_excel(session.run_dir(run_id) / "tfopt_results.xlsx", sheet_name=None)
    cli = pd.read_excel(ref.workbook, sheet_name=None)
    for sheet in ("Alpha Values", "Beta Values", "Estimated"):
        np.testing.assert_array_equal(gui[sheet].select_dtypes("number").to_numpy(),
                                      cli[sheet].select_dtypes("number").to_numpy())
    assert gui["Beta Values"]["Source"].tolist() == cli["Beta Values"]["Source"].tolist()

    log = "\n".join(session.status(run_id)["log"])
    assert log and str(session.workdir) not in log and "<workdir>/runs/" in log

    res = session.results(run_id)
    assert json.loads(json.dumps(res, allow_nan=False)) == res
    for name in ("metrics", "convergence", "multistart", "constraint_checks", "alpha", "beta", "tf_sources",
                 "kkt_conditions", "kkt_multipliers", "prediction_check"):
        assert res["tables"][name]["rows"], name
    assert "Source" in res["tables"]["beta"]["columns"]
    s = res["summary"]
    assert s["objective"] == ref.best_objective and s["selected_start"] == ref.selected_start
    assert s["starts"] == 2 and s["constraint_checks_passed"] == s["constraint_checks"] > 0
    assert s["negative_prediction_targets"] == api.read_results(cfg.results_dir).run_config["negative_predictions"]["targets"]
    assert s["kkt_passed"] == s["kkt_conditions"] == 4 and s["tf_sources"] == {"protein": 2, "mrna": 1,
                                                                                 "first_site": 0, "site": 0}

    # the bundle download: offered when the zip exists, absent (404, bundle None) when it does not
    if res["bundle"] is None:
        with pytest.raises(FileNotFoundError):
            session.bundle_path(run_id)
        fake = session.run_dir(run_id) / f"{run_id}.tfopt.zip"
        fake.write_bytes(b"PK\x05\x06" + b"\0" * 18)
        assert session.results(run_id)["bundle"] == fake.name
    assert session.bundle_path(run_id).name == f"{run_id}.tfopt.zip"

    httpd = make_server(session, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        code, data = _req(base + f"/api/bundle?run={run_id}&token={session.token}")
        assert code == 200 and data[:2] == b"PK"
        code, body = _api(base, session, f"/api/results?run={run_id}")
        assert code == 200 and json.loads(body)["summary"]["selected_start"] == ref.selected_start
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_run_can_be_cancelled(tmp_path):
    session = Session(tmp_path / "gui", max_upload_bytes=1 << 20)
    ex = session.use_example_files()
    run_id = session.start_run({**ex["settings"], "n_starts": 400, "n_jobs": 1, "plots": False,
                                "fit_analysis": False, "report": False}, ex["files"])
    time.sleep(3)
    session.cancel(run_id)
    st = _wait(session, run_id, timeout=60)
    assert st["state"] == "cancelled"
    assert not session.is_alive(run_id)
    with pytest.raises(FileNotFoundError):
        session.results(run_id)


def test_tfopt_app_command_line(tmp_path, monkeypatch, capsys):
    """``tfopt-app --workdir --port --max-upload-mb --no-browser`` (as kinopt-app); the server is a stand-in."""
    import tfopt.app.server as server_mod
    from tfopt.app.__main__ import main
    seen = {}

    class FakeServer:
        server_address = ("127.0.0.1", 54321)

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            seen["closed"] = True

    def fake_make_server(session, port=0):
        seen.update(session=session, port=port)
        return FakeServer()

    monkeypatch.setattr(server_mod, "make_server", fake_make_server)
    monkeypatch.setattr("webbrowser.open", lambda url: seen.setdefault("browser", url))
    assert main(["--workdir", str(tmp_path / "w"), "--port", "0", "--max-upload-mb", "1", "--no-browser"]) == 0
    s = seen["session"]
    assert s.workdir == (tmp_path / "w").resolve() and s.max_upload_bytes == 2 ** 20 and seen["port"] == 0
    assert seen["closed"] and "browser" not in seen
    assert f"http://127.0.0.1:54321/?token={s.token}" in capsys.readouterr().out
    from tfopt.cli import build_parser
    assert build_parser().parse_args(["app"]).app_args == []


def test_config_option_prefills_the_settings(tmp_path, monkeypatch, capsys):
    """``tfopt-app --config`` (KinOpt 0.11.0): the config's settings (declarations included, paths not) are the GUI's
    defaults, and a run uses them for every setting the browser leaves unchanged."""
    from tfopt.app.backend import Session
    from tfopt.examples import write_example
    config = write_example(tmp_path / "ex", n_starts=3)
    (tmp_path / "ex" / "config.toml").write_text(config.read_text().replace("start_seed = 0", "start_seed = 5"))
    session = Session(tmp_path / "work", config=config)
    values = session.defaults()["values"]
    assert values["time_unit"] == "min" and values["value_type"] == "linear_fc" and values["time_points"] == []
    assert values["n_starts"] == 3 and values["start_seed"] == 5 and session.config == config.resolve()
    cfg = session.run_config({"n_starts": 1})                       # unchanged settings come from the config
    assert cfg.n_starts == 1 and cfg.start_seed == 5 and cfg.time_unit == "min"
    assert cfg.input1 == (tmp_path / "work/inputs/input1.csv").resolve()   # paths stay in the working folder
    assert Session(tmp_path / "plain").defaults()["values"]["time_unit"] == ""

    import tfopt.app.server as server_mod
    from tfopt.app.__main__ import main

    class FakeServer:
        server_address = ("127.0.0.1", 54321)

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    seen = {}
    monkeypatch.setattr(server_mod, "make_server", lambda session, port=0: seen.setdefault("s", session) and FakeServer())
    assert main(["--workdir", str(tmp_path / "w"), "--config", str(config), "--no-browser"]) == 0
    assert seen["s"].config == config.resolve() and f"Settings from {config.resolve()}" in capsys.readouterr().out
    assert main(["--workdir", str(tmp_path / "w2"), "--config", str(tmp_path / "missing.toml"), "--no-browser"]) == 2
    assert "missing.toml" in capsys.readouterr().err


# --------------------------------------------------------------------------------------- the study folder

def _study_zip(folder, prefix="my_study/"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for p in folder.rglob("*"):
            if p.is_file():
                z.write(p, prefix + p.relative_to(folder).as_posix())
        z.writestr(prefix + "../../evil.csv", "x")
        z.writestr(prefix + "results_tfopt/big.csv", "x")
    return buffer.getvalue()


def test_a_study_folder_is_the_one_upload(tmp_path):
    from tfopt.examples import write_example_study
    data = _study_zip(write_example_study(tmp_path / "source", n_starts=2))
    session = Session(tmp_path / "work", max_upload_bytes=1 << 20)
    httpd = make_server(session, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base, h = f"http://127.0.0.1:{httpd.server_address[1]}", {"X-TFOpt-Token": session.token}
    try:
        assert _req(base + "/api/upload?role=study&filename=s.xlsx", data=b"x", headers=h, method="POST")[0] == 415
        code, body = _req(base + "/api/upload?role=study&filename=s.zip", data=b"x", headers=h, method="POST")
        assert code == 400 and b"study folder" in body
        code, body = _req(base + "/api/upload?role=study&filename=s.zip", data=data, headers=h, method="POST")
        up = json.loads(body)
        assert code == 200 and up["path"] == "inputs/study" and up["settings"]["n_starts"] == 2
        kept = sorted(p.relative_to(session.workdir / "inputs/study").as_posix()
                      for p in (session.workdir / "inputs/study").rglob("*") if p.is_file())
        assert kept == ["data.xlsx", "network/edges.parquet", "network/manifest.json", "network/nodes.parquet",
                        "tfopt.toml"]
        assert not list(tmp_path.rglob("evil.csv"))
        code, body = _api(base, session, "/api/validate", {"inputs": {"study": up["path"]}, "settings": up["settings"]})
        assert code == 200 and json.loads(body)["ok"]
    finally:
        httpd.shutdown()
        httpd.server_close()
    settings = {**up["settings"], "n_jobs": 1, "plots": False, "fit_analysis": False, "report": False}
    st = _wait(session, session.start_run(settings, {"study": up["path"]}))
    assert st["state"] == "done", st
    assert (session.workdir / "runs" / st["run"] / "tfopt_results.xlsx").exists()


def test_the_example_is_a_study(tmp_path):
    session = Session(tmp_path / "work")
    ex = session.use_example()
    assert ex["files"] == {"study": "inputs/study"} and session.validate(ex["files"], ex["settings"])["ok"]
    cfg = session.run_config({**ex["settings"], "condition": "default"}, ex["files"], run_id="r1")
    assert cfg.study == session.workdir / "inputs/study" and cfg.results_dir == session.workdir / "runs/r1"
    with pytest.raises(ValueError):
        session.run_config({**ex["settings"], "study": "/etc"}, ex["files"])
    with pytest.raises(PathError):
        session.run_config(ex["settings"], {"study": "../../etc"})


def test_the_app_starts_with_the_shipped_configuration(tmp_path):
    """The repository's config.toml declares no inputs on purpose; its settings still pre-fill the app."""
    from pathlib import Path
    session = Session(tmp_path / "work", config=Path(__file__).resolve().parents[1] / "config.toml")
    assert session.preset["method"] == "scipy-slsqp" and not session.preset["time_unit"]
    ex = session.use_example()
    assert session.validate(ex["files"], ex["settings"])["ok"]
    with pytest.raises(ValueError, match="nothing is assumed"):
        session.run_config({})
