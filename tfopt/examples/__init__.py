"""A small synthetic example project, shipped with TFOpt, for trying the command line, the library and the GUI.

``write_example_study(folder)`` (or ``tfopt example <folder>``) writes a study folder: ``data.xlsx`` and ``network/``, with
a ``config.toml`` using few starts. ``write_example(folder)`` writes the same data as separate files: ``data/input1.csv`` (TF protein and phosphosite
series), ``data/input3.csv`` (mRNA series) and ``data/network/`` (a ptmweave-network/1 folder with the TF → target
edges), with a ``config.toml`` using few starts, so a full run takes seconds. It shows every case of TFOpt's model: a
TF with a protein row and sites (TFA), with a protein row only (TFB), with sites but no protein row (TFC: its mRNA is
used, logged), and a TF with no series (TFD: excluded with its edge, logged). The targets G1–G4 are computed from known
α and β by the model itself, so a run can recover them. Accessions, gene symbols, times and values are invented (the
values from a fixed seed); they illustrate the file formats, not biology. No data file is shipped.
"""
from __future__ import annotations

from pathlib import Path

_STUDY_CONFIG = """# TFOpt example study (written by `tfopt example`).
[study]
name = "{name}"

# Settings of TFOpt; every one not given here has its default.
[tfopt]
loss_type = 0
n_starts = {n_starts}
n_jobs = 1
"""

_CONFIG = """# TFOpt example project (written by `tfopt example`). Every setting not given here has its default.
[paths]
data_dir    = "data"
results_dir = "results"

[tfopt]
input1   = "input1.csv"
input3   = "input3.csv"
network  = "network"
out_file = "tfopt_results.xlsx"
time_unit  = "min"
value_type = "linear_fc"
tf_protein_source = "protein_then_mrna"
ms_alignment = "by_time"
start_seed = 0
prediction_transform = "clip"
lower_bound = -4.0
upper_bound = 4.0
loss_type = 0

[tfopt.modes.local]
method = "scipy-slsqp"
n_starts = {n_starts}
jitter_scale = 0.10
seed = 123
maxiter = 20000
tol = 1e-10
n_jobs = 1
"""

#: Invented times (min): input1's columns and input3's. 15 min is not measured in input1 (interpolated by time).
_MS_TIMES = [0, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 360]
_RNA_TIMES = [5, 15, 30, 60, 90, 120, 180, 240, 360]


def example_grids():
    """(ms_time_points, time_points) of the example project: the times input1's and input3's columns name (min)."""
    return [float(t) for t in _MS_TIMES], [float(t) for t in _RNA_TIMES]


#: Gene symbol -> accession; both invented (the accessions have UniProt's format and are not UniProt entries).
ACCESSIONS = {"TFA": "Z9ZZT1", "TFB": "Z9ZZT2", "TFC": "Z9ZZT3", "TFD": "Z9ZZT4",
              "G1": "Z9ZZG1", "G2": "Z9ZZG2", "G3": "Z9ZZG3", "G4": "Z9ZZG4"}
#: input1 rows (GeneID, Psite); Psite None is a protein row. TFD has no row and no mRNA.
_INPUT1_ROWS = [("TFA", None), ("TFA", "S_10"), ("TFA", "T_20"), ("TFB", None), ("TFC", "S_5"), ("TFC", "Y_7")]
#: True β per TF: TF-level term first (protein row, or mRNA for TFC), then its sites in input1 order.
_BETA = {"TFA": [0.6, 0.5, -0.1], "TFB": [1.0], "TFC": [0.7, 0.2, 0.1]}
TRUE_BETA = {ACCESSIONS[tf]: values for tf, values in _BETA.items()}
#: True α per target (TFs in edge order; TFD's edge is excluded, so G4's α are over TFA, TFB).
_ALPHA = {"G1": {"TFA": 1.0}, "G2": {"TFA": 0.3, "TFB": 0.7}, "G3": {"TFB": 0.4, "TFC": 0.6},
          "G4": {"TFA": 0.5, "TFB": 0.5}}
TRUE_ALPHA = {ACCESSIONS[g]: {ACCESSIONS[tf]: a for tf, a in al.items()} for g, al in _ALPHA.items()}
_EDGES = [("TFA", "G1"), ("TFA", "G2"), ("TFB", "G2"), ("TFB", "G3"), ("TFC", "G3"), ("TFA", "G4"), ("TFB", "G4"),
          ("TFD", "G4")]
_SEED = 7


def example_tables():
    """Generate the example's input tables (input1, input3, edges) from a fixed seed.

    Returns:
        tuple[DataFrame, DataFrame, DataFrame]: input1 (uniform in [0.5, 2] at the MS times), input3 (the targets
        G1–G4 from the known α and β at the RNA times, plus TFC's mRNA) and the TF → target edges (Source, Target).
        GeneID, Source and Target are accessions; the column ``gene`` holds the symbol, for display.
    """
    import numpy as np
    import pandas as pd
    from tfopt.processing.tfseries import align_to_rna
    from tfopt.processing.timecols import format_time
    rng = np.random.default_rng(_SEED)
    ms, rna = example_grids()
    ms_cols, rna_cols = [format_time(t) for t in ms], [format_time(t) for t in rna]
    values = {(g, p): rng.uniform(0.5, 2.0, size=len(ms_cols)) for g, p in _INPUT1_ROWS}
    input1 = pd.DataFrame([{"GeneID": ACCESSIONS[g], "gene": g, "Psite": p, **dict(zip(ms_cols, values[(g, p)]))}
                           for g, p in _INPUT1_ROWS])
    at = {k: align_to_rna(v, ms, rna) for k, v in values.items()}
    mrna_tfc = rng.uniform(0.5, 2.0, size=len(rna_cols))
    base = {"TFA": at[("TFA", None)], "TFB": at[("TFB", None)], "TFC": mrna_tfc}
    sites = {"TFA": [at[("TFA", "S_10")], at[("TFA", "T_20")]], "TFB": [], "TFC": [at[("TFC", "S_5")],
                                                                                    at[("TFC", "Y_7")]]}
    activity = {tf: _BETA[tf][0] * base[tf] + sum(b * s for b, s in zip(_BETA[tf][1:], sites[tf])) for tf in _BETA}
    series = {g: np.maximum(sum(a * activity[tf] for tf, a in al.items()), 0.0) for g, al in _ALPHA.items()}
    series["TFC"] = mrna_tfc
    input3 = pd.DataFrame([{"GeneID": ACCESSIONS[g], "gene": g, **dict(zip(rna_cols, v))} for g, v in series.items()])
    edges = pd.DataFrame([(ACCESSIONS[a], ACCESSIONS[b]) for a, b in _EDGES], columns=["Source", "Target"])
    return input1, input3, edges


def example_inputs(folder) -> dict:
    """Write input1.csv, input3.csv and the network folder into ``folder``; returns their paths by RunConfig name."""
    import tempfile
    from tfopt.processing.ptmweave_net import convert_input4
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    input1, input3, edges = example_tables()
    paths = {"input1": folder / "input1.csv", "input3": folder / "input3.csv", "network": folder / "network"}
    input1.to_csv(paths["input1"], index=False)
    input3.to_csv(paths["input3"], index=False)
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "input4.csv"
        edges.to_csv(table, index=False)
        convert_input4(table, paths["network"], licence="BSD-3-Clause (invented example data)", redistributable=True)
    return paths


def write_example(folder, n_starts=4) -> Path:
    """Write the example project (``config.toml`` and ``data/``) into ``folder``; returns the config path.

    Raises:
        FileExistsError: ``folder/config.toml`` exists (nothing is overwritten).
    """
    folder = Path(folder)
    config = folder / "config.toml"
    if config.exists():
        raise FileExistsError(f"{config} exists; choose an empty folder")
    example_inputs(folder / "data")
    config.write_text(_CONFIG.format(n_starts=int(n_starts)))
    return config


def write_example_study(folder, n_starts=4) -> Path:
    """Write the example as a study folder (``data.xlsx``, ``network/``, ``config.toml``); returns the folder.

    Raises:
        FileExistsError: The folder has a data.xlsx or a config.toml (nothing is overwritten).
    """
    import shutil
    import tempfile

    import pandas as pd
    folder = Path(folder)
    for name in ("data.xlsx", "config.toml"):
        if (folder / name).exists():
            raise FileExistsError(f"{folder / name} exists; choose an empty folder")
    folder.mkdir(parents=True, exist_ok=True)
    input1, input3, _ = example_tables()
    input1 = input1.rename(columns={"GeneID": "protein"})
    sites = input1[input1["Psite"].notna()].copy()
    parts = sites.pop("Psite").str.split("_")
    for at, (name, value) in enumerate((("residue", parts.str[0]), ("position", parts.str[1].astype(int)), ("ptm", "phospho")), 2):
        sites.insert(at, name, value)
    with pd.ExcelWriter(folder / "data.xlsx") as book:
        input3.rename(columns={"GeneID": "protein"}).to_excel(book, sheet_name="mrna", index=False)
        input1[input1["Psite"].isna()].drop(columns="Psite").to_excel(book, sheet_name="protein", index=False)
        sites.to_excel(book, sheet_name="phospho", index=False)
        pd.DataFrame({"sheet": ["mrna", "protein", "phospho"], "time_unit": "min", "value_type": "linear_fc"}).to_excel(
            book, sheet_name="meta", index=False)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(example_inputs(tmp)["network"], folder / "network")
    (folder / "config.toml").write_text(_STUDY_CONFIG.format(name=folder.name, n_starts=int(n_starts)))
    return folder
