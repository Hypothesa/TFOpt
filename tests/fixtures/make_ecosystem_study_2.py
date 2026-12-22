"""Build ``tests/fixtures/ecosystem_study_2/``: the second study shared with KinOpt, where the tools can really differ.

Everything is invented: the accessions, the sites, the network and the curves, which follow from ``TRUE_ALPHA`` and
``TRUE_BETA``, so that both fits can be checked against known weights.

| Kinase | Data | Expected |
|---|---|---|
| KIN1 | protein and its site S12 | fitted |
| KIN2 | protein | fitted |
| KIN3 | its sites S30 and T35 only | fitted (a kinase has data if its protein or any of its phosphosites is measured) |
| KIN4 | none | dropped by KinOpt and PhosKinTime |
| KIN5 | none, but a ``kinase_drive`` in mechanism.toml | dropped by KinOpt, kept by PhosKinTime |

| Site | Kinases | Expected |
|---|---|---|
| SUBA S10 | KIN1, KIN2 (and the phosphatase PHO1) | shares 0.7 and 0.3 |
| SUBA T20 | KIN1, KIN3 | shares 0.4 and 0.6 |
| SUBA S30 | KIN2, KIN4 | loses KIN4: conditional |
| SUBA Y40 | KIN1, KIN2, KIN5 | loses KIN5 in KinOpt: conditional; weights 1 in PhosKinTime |
| SUBB S15 | KIN4 | no kinase left |
| SUBB T25 | KIN5 | not fitted in KinOpt, driven in PhosKinTime |
| SUBB S35 | KIN1, KIN2, KIN3 | shares 0.5, 0.2 and 0.3 |

TFs: TFA (protein and S5) activates, TFB (protein and S8) represses (its own level has a negative beta), TFC has only mRNA.
Targets: SUBA (TFA, TFB), SUBB (TFA, TFB, TFC), GEN1 (TFB, TFC).

Usage (only to rebuild the fixture; the tests use the committed files):
    python tests/fixtures/make_ecosystem_study_2.py --phoskintime "<python> -m phoskintime" --ptmweave <ptmweave> \\
        --ptmweave-python <python with ptmweave>
"""
import argparse
import re
import shlex
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "ecosystem_study_2"
MS = [0, 5, 10, 20, 30, 60, 90, 120, 240]   # min
RNA = [0, 0.5, 1, 1.5, 2, 4]                # h
# No UniProt entry, active or deleted, has these accessions (checked 2026-12-22)
IDS = {"KIN1": "Z9ZZE2", "KIN2": "Z9ZZE3", "KIN3": "Z9ZZE5", "KIN4": "Z9ZZF2", "KIN5": "Z9ZZF4", "PHO1": "Z9ZZF5",
       "SUBA": "Z9ZZG1", "SUBB": "Z9ZZG4", "GEN1": "Z9ZZG5", "TFA": "Z9ZZH1", "TFB": "Z9ZZH3", "TFC": "Z9ZZH5"}
DRIVE = "1 + 0.9 * t / 90 * exp(1 - t / 90)"   # KIN5, in mechanism.toml

# kinase -> site and TF -> target: the weights behind the curves
KINASES = {("SUBA", "S", 10): {"KIN1": 0.7, "KIN2": 0.3}, ("SUBA", "T", 20): {"KIN1": 0.4, "KIN3": 0.6},
           ("SUBA", "S", 30): {"KIN2": 0.5, "KIN4": 0.5}, ("SUBA", "Y", 40): {"KIN1": 0.4, "KIN2": 0.2, "KIN5": 0.4},
           ("SUBB", "S", 15): {"KIN4": 1.0}, ("SUBB", "T", 25): {"KIN5": 1.0},
           ("SUBB", "S", 35): {"KIN1": 0.5, "KIN2": 0.2, "KIN3": 0.3}}
TRUE_ALPHA = {"SUBA": {"TFA": 0.6, "TFB": 0.4}, "SUBB": {"TFA": 0.3, "TFB": 0.3, "TFC": 0.4}, "GEN1": {"TFB": 0.7, "TFC": 0.3}}
TRUE_BETA = {"KIN1": {"": 0.6, "S12": 0.4}, "KIN2": {"": 1.0}, "KIN3": {"S30": 0.7, "T35": 0.3},
             "TFA": {"": 0.5, "S5": 0.5}, "TFB": {"": -0.8, "S8": 1.8}, "TFC": {"": 1.0}}


def pulse(t, amplitude, peak):
    """A fold-change curve that starts at 1 and peaks at ``1 + amplitude``."""
    t = np.asarray(t, dtype=float)
    return 1 + amplitude * t / peak * np.exp(1 - t / peak)


#: The measured components of the kinases and TFs: (amplitude, peak in min). The kinases' curves differ clearly, so that
#: the shares can be told apart.
SHAPES = {("KIN1", ""): (2.0, 5), ("KIN1", "S12"): (1.5, 120), ("KIN2", ""): (-0.6, 30), ("KIN3", "S30"): (3.0, 60),
          ("KIN3", "T35"): (-0.7, 10), ("TFA", ""): (0.6, 60), ("TFA", "S5"): (1.5, 30), ("TFB", ""): (0.5, 100),
          ("TFB", "S8"): (-0.3, 40), ("TFC", ""): (1.0, 150)}


def activity(name, t):
    if name == "KIN5":
        return 1 + 0.9 * np.asarray(t, float) / 90 * np.exp(1 - np.asarray(t, float) / 90)
    if name == "KIN4":
        return pulse(t, 1.4, 45)       # exists in this world, but nobody measured it
    return sum(b * pulse(t, *SHAPES[name, part]) for part, b in TRUE_BETA[name].items())


def replicates(rows, times, convert):
    """Two replicates, 4 % apart after the first time, whose mean is the curve."""
    out = []
    for name, sign in (("r1", 1), ("r2", -1)):
        for ident, curve in rows:
            v = curve * np.where(np.arange(len(times)) == 0, 1, 1 + 0.02 * sign)
            out.append({**ident, "replicate": name, **dict(zip(map(str, times), convert(v, name)))})
    return pd.DataFrame(out)


def data():
    ms, rna = np.array(MS, float), np.array(RNA, float) * 60
    protein = [(g, pulse(ms, *SHAPES[g, ""])) for g in ("KIN1", "KIN2", "TFA", "TFB")]
    protein += [("SUBA", pulse(ms, 0.2, 120)), ("SUBB", pulse(ms, 0.3, 150)), ("GEN1", pulse(ms, 0.1, 90))]
    sites = {k: sum(a * activity(kin, ms) for kin, a in v.items()) for k, v in KINASES.items()}
    for (g, part), shape in SHAPES.items():
        if part and (g, part[0], int(part[1:])) not in sites:
            sites[g, part[0], int(part[1:])] = pulse(ms, *shape)
    mrna = [(g, sum(a * activity(tf, rna) for tf, a in v.items())) for g, v in TRUE_ALPHA.items()]
    mrna += [("TFC", pulse(rna, *SHAPES["TFC", ""])), ("TFA", pulse(rna, 0.1, 60)), ("TFB", pulse(rna, 0.2, 60))]
    return {
        "protein": replicates([({"protein": IDS[g], "gene": g}, v) for g, v in protein], MS, lambda v, r: v.round(8)),
        "phospho": replicates([({"protein": IDS[g], "gene": g, "residue": r, "position": n, "ptm": "phospho"}, v)
                               for (g, r, n), v in sorted(sites.items())], MS, lambda v, r: v.round(8)),
        "mrna": replicates([({"protein": g}, v) for g, v in mrna], RNA, lambda v, r: np.log2(v).round(8)),
        "meta": pd.DataFrame([("protein", "min", "linear_fc"), ("phospho", "min", "linear_fc"), ("mrna", "h", "log2_fc")],
                             columns=["sheet", "time_unit", "value_type"]),
    }


def site(g, r, n):
    return f"{IDS[g]}-{r}-{n}-phospho"


def edges():
    """``(source, target, edge type, sign)``."""
    out = [(IDS[k], site(*s), "enzyme->site", 1) for s, v in KINASES.items() for k in v]
    out += [(IDS["PHO1"], site("SUBA", "S", 10), "enzyme->site", -1)]
    out += [(IDS[tf], IDS[g], "tf->gene", -1 if tf == "TFB" else 1) for g, v in TRUE_ALPHA.items() for tf in v]
    return out + [(IDS["KIN1"], IDS["SUBA"], "protein-protein", 0)]


NETWORK = '''
import hashlib, json, sys
import pandas as pd, ptmweave as pw
from ptmweave.connectors import source_meta
edges, genes, out = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
by = "CC BY 4.0"
nodes = {}
for i in [x for e in edges for x in e[:2]] + list(genes):
    p = i.split("-")
    nodes[i] = {"id": i, "kind": "site" if len(p) > 1 else "protein", "uniprot": p[0], "gene": genes[p[0]],
                "residue": p[1] if len(p) > 1 else None, "position": int(p[2]) if len(p) > 1 else None,
                "ptm": p[3] if len(p) > 1 else None, "in_input": True}
entities = "uniprot\\n" + "\\n".join(genes) + "\\n"
rows = [{"source_id": s, "target_id": t, "edge_type": k, "sign": sign, "score": 1.0, "evidence_class": "curated",
         "source_db": "omnipath", "db_version": "example-2", "reference": None, "licence": by} for s, t, k, sign in edges]
manifest = {"format": pw.FORMAT, "ptmweave_version": pw.__version__, "created": "2026-01-01T00:00:00+00:00",
            "input": {"file": "entities.csv", "sha256": hashlib.sha256(entities.encode()).hexdigest(), "rows": len(genes)},
            "sources": {"omnipath": {**source_meta("omnipath"), "title": "OmniPath (invented example rows)",
                                     "version": "example-2", "licence": by, "files": [],
                                     "citation": "invented example data; cite nothing"}},
            "filters": {"sources": ["omnipath"], "expand": None}, "unmapped": [],
            "licences": {"licences": [by], "non_commercial": False, "no_redistribution": False,
                         "notes": ["Invented example network."]}, "counts": {}}
pw.Network(pd.DataFrame(nodes.values()), pd.DataFrame(rows), manifest).write(out, csv=True)
open(out + "/entities.csv", "w").write(entities)
'''


def mapping():
    """An invented UniProt table for ``ptmweave map --mapping``."""
    residues = {}
    for (g, r, n) in [*KINASES, *((g, p[0], int(p[1:])) for g, p in SHAPES if p)]:
        residues.setdefault(g, {})[n] = r
    return pd.DataFrame([(a, g, "", "".join(residues.get(g, {}).get(k, "A") for k in range(1, 61))) for g, a in IDS.items()],
                        columns=["uniprot", "gene", "synonyms", "sequence"])


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--phoskintime", required=True, help="the phoskintime command")
    p.add_argument("--ptmweave", required=True, help="the ptmweave command")
    p.add_argument("--ptmweave-python", required=True, help="the Python of ptmweave's environment")
    args = p.parse_args()
    shutil.rmtree(OUT, ignore_errors=True)
    subprocess.run([*shlex.split(args.phoskintime), "study", "init", str(OUT)], check=True)
    shutil.rmtree(OUT / "network", ignore_errors=True)
    subprocess.run([*shlex.split(args.ptmweave_python), "-c", NETWORK, json.dumps(edges()),
                    json.dumps({a: g for g, a in IDS.items()}), str(OUT / "network")], check=True)
    subprocess.run([args.ptmweave, "check", str(OUT / "network")], check=True)
    with pd.ExcelWriter(OUT / "data.xlsx") as book:
        for sheet, frame in data().items():
            frame.to_excel(book, sheet_name=sheet, index=False)
    mechanism = OUT / "mechanism.toml"
    mechanism.write_text(mechanism.read_text(encoding="utf-8").rstrip() + f'''

# ---- KIN5 has no data: its drive is declared here
[[inputs]]
id = "kinase_drive"
kind = "expr"
value = "{DRIVE}"
grid = {MS}
kinases = ["{IDS['KIN5']}"]
source = "invented"
''', encoding="utf-8")
    text = (OUT / "config.toml").read_text(encoding="utf-8")
    for key, value in (("n_starts", "1"), ("profile_likelihood", "false"), ("cores", "1")):
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text, count=1)
    before = tomllib.loads(text)
    text = "# Written by `phoskintime study init` (comments removed), with one start and no profiles\n" + "".join(
        line + "\n" for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    assert tomllib.loads(text) == before
    (OUT / "config.toml").write_text(text, encoding="utf-8")
    for tool in ("tfopt", "kinopt"):
        (OUT / f"{tool}.toml").write_text(f"[{tool}]\nn_starts = 8\nn_jobs = 4\n", encoding="utf-8")
    (OUT / "README.md").write_text("# The second study for KinOpt, TFOpt and PhosKinTime\n\nInvented data, with shared sites, "
                                   "kinases without data and a repressor. Built by TFOpt's\n"
                                   "`tests/fixtures/make_ecosystem_study_2.py`, which lists the weights behind the curves. "
                                   "KinOpt's repository holds\nthe same files. Change them only there and copy the folder.\n",
                                   encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "mapping.tsv"
        mapping().to_csv(table, sep="\t", index=False)
        subprocess.run([*shlex.split(args.phoskintime), "study", "map", str(OUT), "--ptmweave", args.ptmweave,
                        "--mapping", str(table), "--offline"], check=True)


if __name__ == "__main__":
    main()
