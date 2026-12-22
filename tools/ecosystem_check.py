"""The end-to-end check of KinOpt, TFOpt and PhosKinTime on one invented study (``tests/fixtures/ecosystem_study``).

1. ``kinopt run STUDY`` and ``tfopt run STUDY``, as a user types them.
2. ``phoskintime study check`` and ``study run`` with both bundles named in ``[study]``.
3. Refusals: the study with a KinOpt or a TFOpt bundle that was fitted on a tampered copy of its network, and with a good
   bundle whose enclosed edge table was altered afterwards (``study run`` only).
4. Numbers: the series each tool read, and the weights PhosKinTime reads from the two bundles.

Each tool is given as its Python command, so that three environments can be used; nothing is imported from the others:

    python tools/ecosystem_check.py --work DIR --kinopt "PY" --tfopt "PY" --phoskintime "PY"

Exit status 0 only if every line says ok. The study folder in the repository is copied, never changed.
"""
import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ecosystem_study"
TOOLS = ("kinopt", "tfopt")
failed = []

READ = """
import json, sys
from phoskintime.study.folder import load
from phoskintime.networkmodel.data.io import read_kinopt, read_tfopt
root = sys.argv[1]
layers = {k: v.rows[["id", "replicate", "time", "value"]].values.tolist() for k, v in load(root).layers.items()}
ka, kb = read_kinopt(root + "/kinopt.kinopt.zip")
ta, tb = read_tfopt(root + "/tfopt.tfopt.zip")
json.dump({"layers": layers, "kinopt": [ka["alpha"].tolist(), kb], "tfopt": [ta["alpha"].tolist(), tb]},
          open(sys.argv[2], "w"), default=str)
"""


def report(what, ok, detail=""):
    print(f"[{'ok' if ok else 'FAILED':6s}] {what}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        failed.append(what)


def call(command, *args, log, timeout=1800):
    start = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        code = subprocess.run([*shlex.split(command), *map(str, args)], stdout=fh, stderr=subprocess.STDOUT,
                              cwd=log.parent, timeout=timeout).returncode
    return code, Path(log).read_text(encoding="utf-8", errors="replace"), time.time() - start


def fit(work, name, commands, network=None):
    """Both tools on a copy of the study (with another edge table if given); returns the bundles by tool."""
    folder = work / name
    shutil.copytree(STUDY, folder)
    if network is not None:
        network.to_parquet(folder / "network" / "edges.parquet", index=False)

    def one(tool):
        code, text, seconds = call(commands[tool], "-m", tool, "run", folder, log=work / f"{name}_{tool}.log")
        found = list((folder / f"results_{tool}").glob(f"*.{tool}.zip"))
        last = text.strip().splitlines()[-1][:160] if text.strip() else "no output"
        report(f"{tool} run ({name})", code == 0 and len(found) == 1, f"{seconds:.0f} s" if code == 0 else f"exit {code}: {last}")
        return found[0] if found else None
    with ThreadPoolExecutor(2) as pool:
        return dict(zip(TOOLS, pool.map(one, TOOLS)))


def study_with(work, name, bundles):
    folder = work / name
    shutil.copytree(STUDY, folder)
    config = folder / "config.toml"
    lines = "".join(f'{tool} = "{tool}.{tool}.zip"\n' for tool in TOOLS)
    config.write_text(config.read_text(encoding="utf-8").replace("[study]\n", "[study]\n" + lines, 1), encoding="utf-8")
    for tool in TOOLS:
        shutil.copy(bundles[tool], folder / f"{tool}.{tool}.zip")
    return folder


def member(bundle, name):
    with zipfile.ZipFile(bundle) as z:
        root = z.namelist()[0].split("/")[0]
        return z.read(f"{root}/{name}")


def series(path, site):
    """``{id: {time: value}}`` of a tool's prepared input (minutes, linear fold changes)."""
    out = {}
    for r in pd.read_csv(path).to_dict("records"):
        psite = r.pop("Psite", None) if site else None
        ident = r.pop("GeneID")
        if isinstance(psite, str) and psite:
            ident = f"{ident}-{psite.replace('_', '-')}-phospho"
        out[ident] = {float(k): float(v) for k, v in r.items() if str(k).replace(".", "", 1).isdigit()}
    return out


def largest(a, b):
    """The largest difference of two ``{key: {time: value}}``; inf if they do not have the same keys and times."""
    if a.keys() != b.keys() or any(a[k].keys() != b[k].keys() for k in a) or not a:
        return float("inf")
    return max(abs(a[k][t] - b[k][t]) for k in a for t in a[k])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True, help="a new folder for the copies and logs")
    for tool in (*TOOLS, "phoskintime"):
        p.add_argument(f"--{tool}", required=True, help=f"the Python command of {tool}'s environment")
    args = p.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    commands, pk = {t: getattr(args, t) for t in TOOLS}, args.phoskintime

    # the tampered network differs in one score, which neither tool uses: only the hash tells the two fits apart
    edges = pd.read_parquet(STUDY / "network" / "edges.parquet")
    tampered = edges.assign(score=edges["score"].fillna(0) + 1)
    good, bad = fit(work, "fit", commands), fit(work, "fit_tampered", commands, tampered)
    if failed:
        return 1

    main_study = study_with(work, "study", good)
    code, text, _ = call(pk, "-m", "phoskintime", "study", "check", main_study, log=work / "check.log")
    errors = [x for x in text.splitlines() if x.startswith("error")]
    report("phoskintime study check accepts both bundles", code == 0, "; ".join(errors)[:300])

    def refusals(tool):
        folder = study_with(work, f"study_tampered_{tool}", {**good, tool: bad[tool]})
        for command in ("check", "run"):
            code, text, _ = call(pk, "-m", "phoskintime", "study", command, folder, log=work / f"refuse_{tool}_{command}.log")
            report(f"phoskintime study {command} refuses the {tool} bundle of the tampered network", code != 0
                   and "another network" in " ".join(text.split()) and not (folder / "results").exists())
        altered = {**good, tool: work / f"altered.{tool}.zip"}
        with zipfile.ZipFile(good[tool]) as a, zipfile.ZipFile(altered[tool], "w", zipfile.ZIP_DEFLATED) as b:
            for i in a.infolist():
                inside = i.filename.endswith("provenance/network/edges.parquet")
                b.writestr(i, (STUDY / "network" / "nodes.parquet").read_bytes() if inside else a.read(i))
        folder = study_with(work, f"study_altered_{tool}", altered)
        code, text, _ = call(pk, "-m", "phoskintime", "study", "run", folder, log=work / f"altered_{tool}_run.log")
        report(f"phoskintime study run refuses a {tool} bundle with an altered edge table inside", code != 0,
               "accepted" if code == 0 else text.strip().splitlines()[-1][:160])
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(refusals, TOOLS))

    read = work / "read.json"
    code, text, _ = call(pk, "-c", READ, main_study, read, log=work / "read.log")
    report("phoskintime reads the study and both bundles", code == 0, "" if code == 0 else text[-300:])
    if code == 0:
        got = json.loads(read.read_text())
        rows = pd.concat([pd.DataFrame(v, columns=["id", "rep", "time", "value"]).assign(layer=k)
                          for k, v in got["layers"].items()])
        mean = rows.groupby(["layer", "id", "time"])["value"].mean()
        ref = {layer: {i: g.droplevel([0, 1]).to_dict() for i, g in mean[[layer]].groupby(level=1)}
               for layer in ("mrna", "protein", "phospho")}
        ms = {**ref["protein"], **ref["phospho"]}
        inputs = work / "fit" / "results_tfopt" / "inputs"
        for what, a, b in (("tfopt", series(inputs / "input1.csv", True), ms),
                           ("tfopt mRNA", series(inputs / "input3.csv", False), ref["mrna"])):
            report(f"{what} series equal phoskintime's replicate means", largest(a, b) < 1e-9, f"{len(a)} series, "
                   f"largest difference {largest(a, b):.1e}")
        observed = pd.read_parquet(BytesIO(member(good["kinopt"], "tables/observed.parquet")))
        kinase = pd.read_parquet(BytesIO(member(good["kinopt"], "resim/kinase_series.parquet")))
        kinase["id"] = kinase["site_id"].where(kinase["site_id"].notna(), kinase["kinase_id"])
        kin = {i: g.set_index("time")["value"].to_dict() for t, c in ((observed, "site_id"), (kinase, "id"))
               for i, g in t.groupby(c)}
        diff = largest(kin, {i: ms[i] for i in kin})
        report("kinopt series equal phoskintime's replicate means", diff < 1e-9, f"{len(kin)} series, largest difference {diff:.1e}")

        for tool, keys in (("kinopt", ["site_id", "kinase_id"]), ("tfopt", ["target_id", "source_id"])):
            alpha, beta = got[tool]
            w = pd.read_parquet(BytesIO(member(good[tool], "tables/edge_weights.parquet")))
            r = pd.read_parquet(BytesIO(member(good[tool], "tables/regulator_weights.parquet")))
            level = r[r["component"].isna()]
            theirs = np.array(sorted(map(float, alpha)))
            same_b = {k: float(v) for k, v in beta.items()} == dict(zip(level.iloc[:, 0], level["beta"]))
            report(f"phoskintime reads {tool}'s weights as written",
                   len(w) == len(theirs) and np.allclose(theirs, np.sort(w["alpha"]), atol=1e-12) and same_b,
                   f"{len(w)} alpha, {len(level)} beta")
            prov = json.loads(member(good[tool], "manifest.json"))["network_provenance"]
            print(f"         {tool} edges_sha256 {prov['edges_sha256'][:16]}... ({prov['edges_file']})")

    code, text, seconds = call(pk, "-m", "phoskintime", "study", "run", main_study, log=work / "run.log")
    bundles = list((main_study / "results").glob("*.pkt.zip"))
    report("phoskintime study run with both bundles", code == 0 and len(bundles) == 1,
           f"{seconds:.0f} s" if code == 0 else text.strip()[-300:])
    if bundles:
        code, text, _ = call(pk, "-m", "phoskintime", "bundle", "verify", bundles[0], log=work / "verify.log")
        report("phoskintime bundle verify", code == 0, text.strip().splitlines()[-1][:200])
        record = json.loads((main_study / "results" / "study" / "study.json").read_text()).get("tool_networks") or {}
        report("the run records that both networks match", all((record.get(t) or {}).get("status") == "match" for t in TOOLS),
               json.dumps({t: (record.get(t) or {}).get("status") for t in TOOLS}))
    print(f"{len(failed)} failed; logs in {work}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
