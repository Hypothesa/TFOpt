"""Build ``tests/fixtures/ecosystem_study/``: one invented study that KinOpt, TFOpt and PhosKinTime all run on.

The network is ptmweave 0.3.0's example network (``ptmweave_example_network/``, invented): kinase KINA (Q9ZZA1)
phosphorylates SUBB (Q9ZZB2) at S8 and T13; TF TFC (Q9ZZC3, site S20) regulates SUBB. The curves are formulas, not
measurements. config.toml and mechanism.toml come from ``phoskintime study init``, ids_input.csv and ids.csv from
``phoskintime study map`` with ptmweave (the mrna sheet names its rows by gene symbol).

The sheets differ on purpose: protein linear fold changes in minutes, phospho intensities in minutes with a baseline, mrna
log2 fold changes in hours; two replicates everywhere.

Usage (only to rebuild the fixture; the tests use the committed files):
    python tests/fixtures/make_ecosystem_study.py --phoskintime "<python> -m phoskintime" --ptmweave <ptmweave>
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
OUT = HERE / "ecosystem_study"
MS = [0, 5, 10, 20, 30, 60, 120, 240]     # min
RNA = [0, 0.5, 1, 2, 4]                   # h
GENES = {"Q9ZZA1": "KINA", "Q9ZZB2": "SUBB", "Q9ZZC3": "TFC", "Q9ZZD4": "PHOD"}


def pulse(t, amplitude, peak):
    """A fold-change curve that starts at 1 and peaks at ``1 + amplitude``."""
    t = np.asarray(t, dtype=float)
    return 1 + amplitude * t / peak * np.exp(1 - t / peak)


def kina(t):
    return pulse(t, 1.2, 20)


def tfc(t):
    return pulse(t, 0.6, 60)


def tfc_s20(t):
    return pulse(t, 1.5, 30)


def replicates(rows, times, convert):
    """Two replicates, 4 % apart after the first time, whose mean is the curve (before ``convert``)."""
    out = []
    for name, sign in (("r1", 1), ("r2", -1)):
        for ident, curve in rows:
            v = curve * np.where(np.arange(len(times)) == 0, 1, 1 + 0.02 * sign)
            out.append({**ident, "replicate": name, **dict(zip(map(str, times), convert(v, name)))})
    return pd.DataFrame(out)


def data():
    ms, rna = np.array(MS, float), np.array(RNA, float) * 60
    protein = [("Q9ZZA1", kina(ms)), ("Q9ZZB2", pulse(ms, 0.3, 120)), ("Q9ZZC3", tfc(ms))]
    sites = [("Q9ZZB2", "S", 8, 1 + 0.9 * (kina(ms) - 1)), ("Q9ZZB2", "T", 13, 1 + 1.1 * (kina(ms) - 1)),
             ("Q9ZZC3", "S", 20, tfc_s20(ms))]
    mrna = [("KINA", pulse(rna, 0.1, 60)), ("SUBB", 1.25 * tfc(rna) - 0.25 * tfc_s20(rna)), ("TFC", pulse(rna, 0.2, 60))]
    return {
        "protein": replicates([({"protein": p, "gene": GENES[p]}, v) for p, v in protein], MS, lambda v, r: v.round(6)),
        "phospho": replicates([({"protein": p, "residue": r, "position": n, "ptm": "phospho"}, v) for p, r, n, v in sites],
                              MS, lambda v, r: (v * {"r1": 2.0e6, "r2": 3.0e6}[r]).round(1)),
        "mrna": replicates([({"protein": g}, v) for g, v in mrna], RNA, lambda v, r: np.log2(v).round(8)),
        "meta": pd.DataFrame([("protein", "min", "linear_fc", None), ("phospho", "min", "intensity", 0),
                              ("mrna", "h", "log2_fc", None)], columns=["sheet", "time_unit", "value_type", "baseline"]),
    }


def mapping():
    """An invented UniProt table for ``ptmweave map --mapping``: the network's proteins and their sites' residues."""
    rows = []
    for accession, gene in GENES.items():
        seq = ["A"] * 40
        for a, r, n in (("Q9ZZB2", "S", 8), ("Q9ZZB2", "T", 13), ("Q9ZZC3", "S", 20)):
            if a == accession:
                seq[n - 1] = r
        rows.append((accession, gene, "", "".join(seq)))
    return pd.DataFrame(rows, columns=["uniprot", "gene", "synonyms", "sequence"])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--phoskintime", required=True, help="the phoskintime command")
    p.add_argument("--ptmweave", required=True, help="the ptmweave command")
    args = p.parse_args()
    shutil.rmtree(OUT, ignore_errors=True)
    subprocess.run([*shlex.split(args.phoskintime), "study", "init", str(OUT)], check=True)
    shutil.rmtree(OUT / "network", ignore_errors=True)
    shutil.copytree(HERE / "ptmweave_example_network", OUT / "network", ignore=shutil.ignore_patterns("README.md"))
    with pd.ExcelWriter(OUT / "data.xlsx") as book:
        for sheet, frame in data().items():
            frame.to_excel(book, sheet_name=sheet, index=False)
    text = (OUT / "config.toml").read_text(encoding="utf-8")
    for key, value in (("n_starts", "1"), ("profile_likelihood", "false"), ("cores", "1")):
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text, count=1)
    before = tomllib.loads(text)
    text = "# Written by `phoskintime study init` (comments removed), with one start and no profiles\n" + "".join(
        line + "\n" for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    assert tomllib.loads(text) == before
    (OUT / "config.toml").write_text(text, encoding="utf-8")
    (OUT / "tfopt.toml").write_text("[tfopt]\nn_starts = 3\nn_jobs = 1\n", encoding="utf-8")
    (OUT / "kinopt.toml").write_text("[kinopt]\nn_starts = 3\nn_jobs = 1\n", encoding="utf-8")
    (OUT / "README.md").write_text("# One study for KinOpt, TFOpt and PhosKinTime\n\nInvented data; built by TFOpt's "
                                   "`tests/fixtures/make_ecosystem_study.py`.\nKinOpt's repository holds the same files. "
                                   "Change them only there and copy the folder.\n", encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "mapping.tsv"
        mapping().to_csv(table, sep="\t", index=False)
        subprocess.run([*shlex.split(args.phoskintime), "study", "map", str(OUT), "--ptmweave", args.ptmweave,
                        "--mapping", str(table), "--offline"], check=True)


if __name__ == "__main__":
    main()
