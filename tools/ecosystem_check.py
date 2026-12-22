"""The end-to-end check of KinOpt, TFOpt and PhosKinTime on an invented study (``tests/fixtures/ecosystem_study``).

1. ``kinopt run STUDY`` and ``tfopt run STUDY``, as a user types them.
2. ``phoskintime study check`` and ``study run`` with both bundles named in ``[study]``.
3. Refusals: the study with a KinOpt or a TFOpt bundle that was fitted on a tampered copy of its network, and with a good
   bundle whose enclosed edge table was altered afterwards (``study run`` only).
4. Numbers: the series each tool read, and the weights PhosKinTime reads from the two bundles.
5. ``--study ecosystem_study_2`` (shared sites, kinases without data, a repressor): which kinase edges each tool kept, what
   the reports say about the differences, the weights PhosKinTime's model used, edge by edge, and the weights the tools
   fitted against the true ones. The study is also run with ``use_kinopt_weights_with_declared_drives = true``.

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

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
STUDY = FIXTURES / "ecosystem_study"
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


def differences(kinopt, tfopt, results):
    """The checks of ``ecosystem_study_2``: ``make_ecosystem_study_2.py`` lists its kinases and sites."""
    nodes = pd.read_parquet(STUDY / "network" / "nodes.parquet").dropna(subset=["gene"])
    gene = dict(zip(nodes["uniprot"], nodes["gene"]))
    edges = pd.read_parquet(STUDY / "network" / "edges.parquet")
    kin = edges[(edges["edge_type"] == "enzyme->site") & (edges["sign"] > 0)]

    def site(i):
        protein, residue, position = str(i).replace("_", "-").split("-")[:3]
        return f"{gene[protein]} {residue}{position}"
    network = {(site(t), gene[s]) for s, t in zip(kin["source_id"], kin["target_id"])}
    record = json.loads(member(kinopt, "manifest.json"))["kinase_data"]
    w = pd.read_parquet(BytesIO(member(kinopt, "tables/edge_weights.parquet")))
    alpha = {(site(t), gene[s]): float(a) for s, t, a in zip(w["kinase_id"], w["site_id"], w["alpha"])}
    dropped = {(site(e["target_id"]), gene[e["source_id"]]) for e in record["dropped_edges"]}
    lost = {"KIN4": {("SUBA S30", "KIN4"), ("SUBB S15", "KIN4")}, "KIN5": {("SUBA Y40", "KIN5"), ("SUBB T25", "KIN5")}}
    # KinOpt 0.12.1 and later fit KIN5 from its declared drive; 0.12.0 dropped it like KIN4 (KinOpt#22).
    fits_drive = bool(record.get("declared_drives"))
    gone = lost["KIN4"] if fits_drive else lost["KIN4"] | lost["KIN5"]
    report(f"kinopt drops the edges of {'KIN4' if fits_drive else 'KIN4 and KIN5'} only, and its bundle lists them",
           dropped == gone and set(alpha) == network - dropped, f"{len(alpha)} of {len(network)} edges fitted")
    flagged = {site(t) for t, c in zip(w["site_id"], w["conditional"]) if c}
    report("kinopt flags the sites that lost one of their kinases", flagged == ({"SUBA S30"} if fits_drive else {"SUBA S30", "SUBA Y40"}), ", ".join(sorted(flagged)))

    meta = json.loads((results / "metadata.json").read_text()).get("inputs_report") or {}
    data = meta.get("kinases_without_data") or {}
    used = pd.read_csv(results / "network_W_global.csv")
    used = {(site(s), gene[k]): float(v) for s, k, v in zip(used["Site"], used["Kinase"], used["Weight"])}
    listed = {(site(f"{p}_{q}"), gene[k]) for p, q, k in data.get("dropped_edges") or ()}
    report("phoskintime drops the edges of KIN4 only, and lists them", listed == lost["KIN4"] and set(used) == network - listed,
           f"{len(used)} of {len(network)} edges used")
    report("phoskintime keeps KIN3, driven by its phosphosites", [gene[k] for k in data.get("sites_driven") or ()] == ["KIN3"])
    report("the site without any kinase is listed", [site(f"{p}_{q}") for p, q in data.get("sites_without_any_kinase") or ()] == ["SUBB S15"])
    compared = meta.get("kinopt_kinase_fallback") or {}
    exempt = [] if fits_drive else ["KIN5"]
    report("the two edge sets are the same" if fits_drive else
           "the two edge sets differ by the declared-drive kinase only, which is exempt", compared.get("status") == "match"
           and [gene[k] for k in compared.get("declared_drive") or ()] == exempt
           and set(used) - set(alpha) == (set() if fits_drive else lost["KIN5"])
           and not any(compared.get(k) for k in ("only_kinopt", "only_phoskintime", "expected")), f"status {compared.get('status')}")
    declared = meta.get("declared_drive_sites") or {}
    shared, alone = ([site("_".join(x)) for x in declared.get(k) or ()] for k in ("sites", "not_fitted"))
    report("no site needs a weight that kinopt did not fit" if fits_drive else "the sites of the declared-drive kinase are listed",
           (shared, alone) == (([], []) if fits_drive else (["SUBA Y40"], ["SUBB T25"])),
           f"with other kinases {shared}, not fitted by kinopt {alone}")
    drive = set() if fits_drive else {s for s, _ in lost["KIN5"]}
    same = {e: alpha[e] for e in used if e[0] not in drive}
    report("phoskintime uses kinopt's alpha on every other site", all(abs(used[e] - a) < 1e-12 for e, a in same.items()), f"{len(same)} edges")
    if not fits_drive:
        report("the edges on the declared-drive kinase's sites take the default weight 1", all(used[e] == 1 for e in used if e[0] in drive)
               and any(a != 1 for e, a in alpha.items() if e[0] in drive), "kinopt: " + ", ".join(
                   f"{e[1]} {a:.3f}" for e, a in alpha.items() if e[0] in drive))

    t = pd.read_parquet(BytesIO(member(tfopt, "tables/edge_weights.parquet")))
    level = pd.read_parquet(BytesIO(member(tfopt, "tables/regulator_weights.parquet")))
    level = level[level["component"].isna()]
    beta = dict(zip(level.iloc[:, 0], level["beta"]))
    # the study's tf_sign_source is "beta": the sign is that of the TF's protein beta, not of the network. TFB, the only
    # repressor of the network, is also the only TF with a negative one, so both rules would give these numbers.
    want = {(d, s): a * beta[s] for s, d, a in zip(t["source_id"], t["target_id"], t["alpha"])}
    m = pd.read_csv(results / "network_tf_mat.csv")
    got = {(d, s): float(v) for d, s, v in zip(m["Target"], m["Source_TF"], m["Weight"])}
    report("phoskintime's TF weights are tfopt's alpha x protein (or mRNA) beta", got.keys() == want.keys()
           and all(abs(got[k] - want[k]) < 1e-12 for k in want), f"{len(want)} edges")
    report("the repressor's weights are negative, the activators' positive", all((v < 0) == (gene[s] == "TFB") for (_, s), v in got.items()))


def recovery(kinopt, tfopt):
    """The fitted weights of ``ecosystem_study_2`` against those its curves were made from."""
    sys.path.insert(0, str(FIXTURES))
    import make_ecosystem_study_2 as made
    symbol = {i: g for g, i in made.IDS.items()}
    w = pd.read_parquet(BytesIO(member(kinopt, "tables/edge_weights.parquet")))
    worst = 0.0
    for s, rows in w.groupby("site_id"):
        protein, residue, position = s.split("-")[:3]
        true = made.KINASES[symbol[protein], residue, int(position)]
        fitted = {symbol[k]: float(a) for k, a in zip(rows["kinase_id"], rows["alpha"])}
        lost = sorted(set(true) - set(fitted))
        if not lost:
            worst = max(worst, *(abs(fitted[k] - true[k]) for k in true))
        print(f"         {symbol[protein]} {residue}{position}: " + ", ".join(
            f"{k} {a:.3f} (true {true[k]})" for k, a in fitted.items()) + (f"; lost {', '.join(lost)}" if lost else ""))
    report("kinopt's shares are within 0.1 of the true ones on the sites that kept all kinases", worst < 0.1, f"largest difference {worst:.3f}")
    t = pd.read_parquet(BytesIO(member(tfopt, "tables/edge_weights.parquet")))
    a = max(abs(v - made.TRUE_ALPHA[symbol[d]][symbol[s]]) for s, d, v in zip(t["source_id"], t["target_id"], t["alpha"]))
    b = pd.read_parquet(BytesIO(member(tfopt, "tables/regulator_weights.parquet")))
    true = {(g, part): v for g in ("TFA", "TFB", "TFC") for part, v in made.TRUE_BETA[g].items()}
    fitted = {(symbol[i], "" if pd.isna(c) else str(c).split("-")[-3] + str(c).split("-")[-2] if "-" in str(c) else str(c).replace("_", "")): float(v)
              for i, c, v in zip(b.iloc[:, 0], b["component"], b["beta"])}
    d = max(abs(fitted[k] - v) for k, v in true.items()) if fitted.keys() == true.keys() else float("inf")
    report("tfopt recovers the true weights, the repressor's included", a < 0.01 and d < 0.02,
           f"alpha within {a:.4f}, beta within {d:.4f}; TFB {fitted.get(('TFB', '')):.3f} and S8 {fitted.get(('TFB', 'S8')):.3f}")


def with_kinopt_weights(pk, work, good):
    """The second study with KinOpt's weights kept on the sites of the declared-drive kinase."""
    folder = study_with(work, "study_kinopt_weights", good)
    config = folder / "config.toml"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "[networkmodel]\n", "[networkmodel]\nuse_kinopt_weights_with_declared_drives = true\n", 1), encoding="utf-8")
    code, text, seconds = call(pk, "-m", "phoskintime", "study", "run", folder, log=work / "run_kinopt_weights.log")
    done = code == 0 and len(list((folder / "results").glob("*.pkt.zip"))) == 1
    report("phoskintime study run with use_kinopt_weights_with_declared_drives", done,
           f"{seconds:.0f} s" if done else text.strip()[-300:])
    if done:
        w = pd.read_parquet(BytesIO(member(good["kinopt"], "tables/edge_weights.parquet")))
        w = {(s.rsplit("-", 1)[0].replace("-", "_"), k): float(a) for s, k, a in zip(w["site_id"], w["kinase_id"], w["alpha"])}
        used = pd.read_csv(folder / "results" / "network_W_global.csv")
        used = {(s, k): float(v) for s, k, v in zip(used["Site"], used["Kinase"], used["Weight"])}
        report("that run keeps kinopt's alpha on every edge kinopt fitted", all(abs(used[e] - a) < 1e-12 for e, a in w.items()),
               f"{len(w)} edges; the others: " + ", ".join(f"{s} {used[s, k]:g}" for s, k in sorted(used.keys() - w.keys())))


def main():
    global STUDY
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True, help="a new folder for the copies and logs")
    for tool in (*TOOLS, "phoskintime"):
        p.add_argument(f"--{tool}", required=True, help=f"the Python command of {tool}'s environment")
    p.add_argument("--study", default="ecosystem_study", choices=("ecosystem_study", "ecosystem_study_2"),
                   help="which shared study (default: %(default)s)")
    args = p.parse_args()
    STUDY = FIXTURES / args.study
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
    second = args.study == "ecosystem_study_2"
    pool = ThreadPoolExecutor(4)     # the runs do not depend on each other
    jobs = [pool.submit(refusals, tool) for tool in TOOLS]
    jobs += [pool.submit(with_kinopt_weights, pk, work, good)] if second else []
    the_run = pool.submit(call, pk, "-m", "phoskintime", "study", "run", main_study, log=work / "run.log")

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
        # a declared drive (0.12.1 and later) is a series of the study's mechanism, not a measured one
        record = json.loads(member(good["kinopt"], "manifest.json")).get("kinase_data") or {}
        drives = {d["kinase"] for d in record.get("declared_drives") or ()}
        kin = {i: v for i, v in kin.items() if i not in drives}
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

    code, text, seconds = the_run.result()
    bundles = list((main_study / "results").glob("*.pkt.zip"))
    report("phoskintime study run with both bundles", code == 0 and len(bundles) == 1,
           f"{seconds:.0f} s" if code == 0 else text.strip()[-300:])
    if bundles:
        code, text, _ = call(pk, "-m", "phoskintime", "bundle", "verify", bundles[0], log=work / "verify.log")
        report("phoskintime bundle verify", code == 0, text.strip().splitlines()[-1][:200])
        record = json.loads((main_study / "results" / "study" / "study.json").read_text()).get("tool_networks") or {}
        report("the run records that both networks match", all((record.get(t) or {}).get("status") == "match" for t in TOOLS),
               json.dumps({t: (record.get(t) or {}).get("status") for t in TOOLS}))
    for job in jobs:
        job.result()
    if second:
        recovery(good["kinopt"], good["tfopt"])
    if second and (main_study / "results" / "metadata.json").is_file():
        differences(good["kinopt"], good["tfopt"], main_study / "results")
    print(f"{len(failed)} failed; logs in {work}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
