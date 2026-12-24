"""Build a TFOpt run bundle from a results folder (as ``kinopt.bundle.build``, for TFOpt's model and outputs).

A run bundle follows phoskintime-vis's bundle conventions: a folder ``<run>.tfopt/`` (optionally zipped to
``<run>.tfopt.zip``) with ``manifest.json`` at the root and the files under ``provenance/``, ``tables/`` (Parquet),
``arrays/`` (``.npy``) and ``resim/``. The tables and their columns are defined by the contract
``contracts/tfopt/1.2/tables.json``; every table is written with the contract's dtypes, and null means missing
(never 0). TFOpt's model: mRNA_i(t) = transform(Σ_TF α_i,TF · (β_TF,0 · X_TF(t) + Σ_s β_TF,s · S_TF,s(t))).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tfopt.bundle.contract import BUNDLE_SCHEMA, load_contract
from tfopt.processing.prepare import entity_id
from tfopt.processing.timecols import parse_time_header

#: TFOpt's Zenodo DOI for all versions (CITATION.cff); the manifest records it beside `tfopt_version`.
TFOPT_DOI = "10.5281/zenodo.24690567"
TFOPT_REPOSITORY = "https://github.com/bibymaths/TFOpt"
#: Inputs larger than this are referenced by sha256 instead of copied (bytes).
DEFAULT_MAX_INPUT_BYTES = 50 * 1024 * 1024
#: Largest |Estimated − reconstruction| for which the workbook counts as reproduced from the inputs.
RECONSTRUCTION_TOL = 1e-10
_PA_TYPES = {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_()}
_ID_COLUMNS = {"mRNA": str, "TF": str, "PSite": str}
#: Column renames of the analysis tables (tfopt.analysis.network_readout) to the contract's names.
_RENAME = {"mRNA": "mrna", "TF": "tf", "PSite": "psite"}
_INPUT_DEPENDENT = ("reconstruction", "tf_activity", "contributions", "regulatory_effect_summary",
                    "protein_phosphosite_components", "target_dominant_regulators", "regulatory_load",
                    "knockout_effects", "edge_contributions", "beta_bound_pressure", "alpha_summary", "fit_quality",
                    "network_edges", "network_nodes")


@contextlib.contextmanager
def _quiet():
    """Suppress logging and stdout while the bundle re-runs analyses on a finished run."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        logging.disable(previous)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find(results_dir: Path, name: str) -> Path | None:
    for candidate in (results_dir / name, results_dir / "General" / name):
        if candidate.exists():
            return candidate
    hits = sorted(results_dir.rglob(name))
    return hits[0] if hits else None


def _site(value):
    """Phosphosite label, or None for a TF-level row (empty or NaN PSite)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return None
    return str(value).strip()


def _network_signs(run_config) -> dict:
    """(TF, target) → sign of the network edge, from the edge table the run read; {} if it is gone or changed."""
    path = _verified_inputs(run_config).get("input4")
    if path is None:
        return {}
    edges = pd.read_csv(path)
    return {(a, b): int(s) for a, b, s in edges[["Source", "Target", "Sign"]].itertuples(index=False)}


def _transform(values, transform):
    from tfopt.fitanalysis.regulatory import _transform as regulatory_transform
    return regulatory_transform(values, transform)


# --------------------------------------------------------------------------------------------- tables

def _tidy_series(sheet: pd.DataFrame, time_points) -> pd.DataFrame:
    cols = list(sheet.columns[1:])
    if [parse_time_header(c) for c in cols] != list(time_points):
        raise ValueError(f"the workbook's time columns {cols} are not the run's RNA times {time_points}")
    out = sheet.rename(columns={sheet.columns[0]: "mrna"})
    out = out.melt(id_vars=["mrna"], value_vars=cols, var_name="col", value_name="value")
    out["time"] = out["col"].map({c: float(time_points[i]) for i, c in enumerate(cols)})
    return out[["mrna", "time", "value"]]


def _parameter_labels(observed, alpha, beta, n_params):
    """Labels of the parameter vector (as tfopt.api.run's KKT labels) and the rows of multistart_parameters.

    α: per mRNA (Observed order) one slot per TF, padded to the widest mRNA; then β per TF (TF-level, then sites).
    Returns ``(labels, rows)`` with rows ``(index, parameter, mrna, tf, component)``, or ``(None, None)`` if the
    vector does not have that shape.
    """
    genes = [str(g) for g in observed["mRNA"]]
    n_beta = len(beta)
    n_slots = n_params - n_beta
    if not genes or n_slots < 0 or n_slots % len(genes):
        return None, None
    n_reg = n_slots // len(genes)
    by_gene = {g: list(alpha.loc[alpha["mRNA"].astype(str) == g, "TF"].astype(str)) for g in genes}
    if any(len(tfs) > n_reg for tfs in by_gene.values()):
        return None, None
    labels, rows = [], []
    for i, gene in enumerate(genes):
        tfs = by_gene[gene]
        for j in range(n_reg):
            tf = tfs[j] if j < len(tfs) else None
            labels.append(f"alpha {gene} {tf if tf is not None else 'padding'}")
            if tf is not None:
                rows.append((i * n_reg + j, "alpha", gene, tf, None))
    for k, (tf, site) in enumerate(zip(beta["TF"].astype(str), beta["PSite"].map(_site))):
        labels.append(f"beta {tf} {site if site is not None else 'TF'}")
        rows.append((n_slots + k, "beta", None, tf, site))
    return labels, rows


def _analysis_table(name, df: pd.DataFrame) -> pd.DataFrame:
    """An analysis table of tfopt.analysis with the contract's lowercase column names (PSite '' → null)."""
    out = df.rename(columns=_RENAME)
    if name == "beta_bound_pressure":
        out = out.rename(columns={"Value": "beta"})
    out.columns = [str(c).lower() for c in out.columns]
    if "psite" in out.columns:
        out["psite"] = out["psite"].map(_site)
    return out.reset_index(drop=True)


def _verified_inputs(run_config) -> dict:
    """Input name → path, for the inputs that still exist with the sha256 the run recorded."""
    out = {}
    for item in run_config.get("inputs", []):
        src = Path(item["path"])
        if src.exists() and _sha256(src) == item["sha256"]:
            out[item["name"]] = src
    return out


def _signals(run_config, workbook, inputs):
    """The series the model used for every β row, on the RNA grid: {(tf, site or ''): values} and their source."""
    from tfopt.fitanalysis.workbook import legacy_signals, workbook_signals
    cfg = run_config["config"]
    if "Source" in workbook.beta.columns:
        return workbook_signals(inputs["input1"], workbook.beta, workbook.observed, workbook.times,
                                inputs["input3"], cfg["ms_time_points"], cfg.get("ms_alignment", "by_time"))
    return legacy_signals(inputs["input1"], workbook.observed, len(workbook.times), inputs["input3"])


def _signal_tables(run_config, results_dir, inputs) -> tuple[dict, pd.DataFrame]:
    """tf_activity, contributions and reconstruction (TFOpt's model, in NumPy), and the resim tf_series."""
    from tfopt.analysis import load_run
    run = load_run(results_dir)
    wb = run.workbook
    times = np.asarray(wb.times, dtype=float)
    vectors, source = _signals(run_config, wb, inputs)
    series_rows, activity = [], {}
    for tf, group in wb.beta.groupby("TF", sort=False):
        total, complete = np.zeros(len(times)), True
        for site, beta in zip(group["PSite"], group["Value"].astype(float)):
            values = vectors.get((tf, site))
            if values is None:
                complete = complete and beta == 0.0
                values_out = np.full(len(times), np.nan)
            else:
                values_out = np.asarray(values, dtype=float)
                total = total + beta * values_out
            for t, v in zip(times, values_out):
                series_rows.append((tf, _site(site), source.get((tf, site)), float(t), v))
        activity[tf] = total if complete else np.full(len(times), np.nan)
    tf_series = pd.DataFrame(series_rows, columns=["tf", "component", "source", "time", "value"])
    tf_series["site_id"] = [entity_id(tf, s) for tf, s in zip(tf_series["tf"], tf_series["component"])]
    t = {"tf_activity": pd.DataFrame([(tf, float(tm), v) for tf, a in activity.items() for tm, v in zip(times, a)],
                                     columns=["tf", "time", "activity"])}
    contrib_rows, recon_rows = [], []
    for gene in wb.observed.index:
        group = wb.alpha[wb.alpha["mRNA"] == gene]
        total = np.zeros(len(times))
        b = float(wb.baseline.get(gene, 0.0)) if wb.baseline is not None else 0.0
        for tf, a in zip(group["TF"], group["Value"].astype(float)):
            act = activity.get(tf)
            # As tfopt.fitanalysis.regulatory.analyze: only a zero α permits a TF without a complete activity.
            c = np.zeros(len(times)) if a == 0 else np.full(len(times), np.nan) if act is None else a * act
            if b:  # baseline_share: (1 - b) α A, and b added to the sum
                c = (1.0 - b) * c
            total = total + c
            contrib_rows += [(gene, tf, float(tm), v) for tm, v in zip(times, c)]
        if b:
            total = b + total
        estimated = wb.estimated.loc[gene].to_numpy(dtype=float)
        err = float(np.max(np.abs(_transform(total, wb.prediction_transform) - estimated))) if len(group) else np.nan
        recon_rows.append((gene, err if np.isfinite(err) else None, RECONSTRUCTION_TOL,
                           bool(np.isfinite(err) and err <= RECONSTRUCTION_TOL)))
    t["contributions"] = pd.DataFrame(contrib_rows, columns=["mrna", "tf", "time", "contribution"])
    t["reconstruction"] = pd.DataFrame(recon_rows, columns=["mrna", "max_abs_error", "tolerance", "reproduced"])
    return t, tf_series


def _network_tables(edges: pd.DataFrame, knockout: pd.DataFrame) -> dict:
    """network_edges and network_nodes from tfopt.fitanalysis.networks.build_network (contribution mode)."""
    from tfopt.fitanalysis.networks import build_network
    graph = build_network(edges, knockout, mode="contribution")
    deltas = {(r.mRNA, r.TF): float(r.delta_auc) for r in knockout.itertuples()}
    rows = []
    for source, target, d in graph.edges(data=True):
        tf, gene = graph.nodes[source]["label"], graph.nodes[target]["label"]
        rows.append((tf, gene, d["alpha"], d["effect"], deltas.get((gene, tf)),
                     None if d["sign"] is None else float(d["sign"]), float(d["weight"])))
    nodes = [(n, d["kind"], d["label"], int(graph.degree(n))) for n, d in graph.nodes(data=True)]
    return {"network_edges": pd.DataFrame(rows, columns=["tf", "mrna", "alpha", "signed_auc", "delta_auc", "sign",
                                                         "weight"]),
            "network_nodes": pd.DataFrame(nodes, columns=["node", "kind", "label", "degree"])}


def build_tables(results_dir) -> tuple[dict, dict]:
    """Assemble every bundle table from a results folder.

    Args:
        results_dir (str | Path): A results folder written by ``tfopt.api.run`` (or the command line).

    Returns:
        tuple: ``(tables, context)``: ``tables`` maps table name to DataFrame; ``context`` holds the provenance,
        the parameter matrix of the multistart, the TF series used for re-simulation, the verified inputs, and
        ``missing``/``skipped``/``warnings`` entries for the manifest.

    Raises:
        FileNotFoundError: The folder has no run_config.json (a run written before the library API).
    """
    results_dir = Path(results_dir)
    rc_path = results_dir / "run_config.json"
    if not rc_path.exists():
        raise FileNotFoundError(f"{rc_path} is missing: bundles need a run written by tfopt.api.run or tfopt run")
    run_config = json.loads(rc_path.read_text())
    if "network_provenance" not in run_config:
        raise ValueError(f"{rc_path} records no network, time and value declarations: the run was written by TFOpt 0.2 or "
                         "earlier. Write its bundle with that version")
    cfg = run_config["config"]
    workbook = _find(results_dir, cfg.get("out_file", "tfopt_results.xlsx"))
    if workbook is None:
        raise FileNotFoundError(f"{cfg.get('out_file', 'tfopt_results.xlsx')} not found in {results_dir}")
    sheets = pd.read_excel(workbook, sheet_name=None, dtype=_ID_COLUMNS)
    tp = [float(t) for t in cfg["time_points"]]
    lower, upper = float(cfg["lower_bound"]), float(cfg["upper_bound"])
    missing, skipped, warnings = [], [], []

    alpha = sheets["Alpha Values"].copy()
    beta = sheets["Beta Values"].copy()
    observed, estimated = sheets["Observed"], sheets["Estimated"]

    t = {}
    sign = _network_signs(run_config)
    t["edge_weights"] = pd.DataFrame({
        "mrna": alpha["mRNA"], "tf": alpha["TF"], "alpha": alpha["Value"], "target_id": alpha["target_id"],
        "source_id": alpha["source_id"], "target_gene": alpha["target_gene"], "tf_gene": alpha["tf_gene"],
        "network_sign": [sign.get((tf, m)) for tf, m in zip(alpha["TF"], alpha["mRNA"])],
        "conditional": alpha["Conditional"].astype(bool) if "Conditional" in alpha else None,
        "baseline_share": alpha["Baseline Share"].astype(float) if "Baseline Share" in alpha else None,
        "baseline_high": alpha["Baseline High"].astype(bool) if "Baseline High" in alpha else None})
    entities = sheets["Entities"]
    t["entities"] = pd.DataFrame({c: entities[c] for c in ("table", "input", "id", "gene")})
    t["regulator_weights"] = pd.DataFrame({"tf": beta["TF"], "component": beta["PSite"].map(_site),
                                           "source": beta["Source"] if "Source" in beta else None,
                                           "beta": beta["Value"], "lower": lower, "upper": upper,
                                           "source_id": beta["source_id"], "site_id": beta["site_id"],
                                           "tf_gene": beta["tf_gene"],
                                           "beta_status": beta["Status"] if "Status" in beta else None})
    data = run_config.get("tf_data")
    if data:
        if data["dropped_edges"]:
            warnings.append({"code": "tf_data_fallback", "message":
                             f"tf_data_fallback = {data['fallback']}: {len(data['tfs_without_data'])} TF(s) without "
                             f"data, {len(data['dropped_edges'])} edge(s) not fitted (manifest tf_data)"})
        if data["conditional_targets"]:
            warnings.append({"code": "conditional_weights", "message":
                             f"{len(data['conditional_targets'])} target(s) lost a TF: " + data["conditional_weights"]})
        if data["own_gene_edges"]:
            warnings.append({"code": "own_gene_edges", "message":
                             f"{len(data['own_gene_edges'])} TF(s) regulate their own gene (manifest "
                             "tf_data.own_gene_edges)"})
    t["observed"] = _tidy_series(observed, tp)
    t["estimated"] = _tidy_series(estimated, tp)
    t["residuals"] = _tidy_series(sheets["Residuals"], tp)

    summ = pd.read_csv(_find(results_dir, "multistart_summary.csv")).sort_values("start_id").reset_index(drop=True)
    npz = np.load(_find(results_dir, "multistart_params.npz"))
    order = np.argsort(npz["start_id"])
    params = np.asarray(npz["X"], dtype=np.float64)[order]
    start_ids = np.asarray(npz["start_id"])[order].astype(np.int64)
    summ = summ.set_index("start_id").loc[start_ids].reset_index()
    seeds_run = run_config.get("seeds", {}).get("multistart", [])
    seeds = [int(s) if pd.notna(s) else int(seeds_run[int(i)])
             for s, i in zip(summ["seed"] if "seed" in summ else [np.nan] * len(summ), start_ids)]
    selected = int(run_config["selected_start"])
    t["multistart"] = pd.DataFrame({"start": start_ids, "seed": seeds, "objective": summ["fun"],
                                    "success": summ["success"].astype(bool),
                                    "residual": summ["constraint_violation"],
                                    "accepted": summ["accepted"].astype(bool), "selected": start_ids == selected})
    fun = summ["fun"].astype(float)

    def col(name):
        return summ[name] if name in summ else None
    t["convergence"] = pd.DataFrame({
        "start": start_ids, "rank": fun.rank(method="first").astype(np.int64), "objective": fun,
        "delta_from_best": fun - fun.min(), "success": summ["success"].astype(bool),
        "constr_violation": summ["constraint_violation"], "runtime_s": col("runtime_s"),
        "param_l2_norm": np.linalg.norm(params, axis=1), "nit": col("nit"), "final_error": col("final_error"),
        "feasible": summ["feasible"].astype(bool) if "feasible" in summ else summ["success"].astype(bool),
        **{k: col(k) for k in ("kkt_passed", "kkt_stationarity", "kkt_primal_feasibility", "kkt_dual_feasibility",
                               "kkt_complementary_slackness")}})

    labels, label_rows = _parameter_labels(observed, alpha, beta, params.shape[1])
    if labels is None:
        missing.append({"item": "table multistart_parameters",
                        "reason": "the parameter vectors do not match the workbook's α and β layout"})
        labels = [f"p{i}" for i in range(params.shape[1])]
    else:
        rows = [(int(sid), idx, kind, g, tf, comp, float(x[idx]))
                for sid, x in zip(start_ids, params) for idx, kind, g, tf, comp in label_rows]
        t["multistart_parameters"] = pd.DataFrame(rows, columns=["start", "index", "parameter", "mrna", "tf",
                                                                 "component", "value"])
        t["multistart_parameters"]["site_id"] = [
            entity_id(tf, comp) if kind == "beta" else None
            for kind, tf, comp in t["multistart_parameters"][["parameter", "tf", "component"]].itertuples(index=False)]
        if selected in set(start_ids.tolist()):
            x = params[list(start_ids).index(selected)]
            wb_values = np.r_[alpha["Value"].to_numpy(float), beta["Value"].to_numpy(float)]
            diff = float(np.max(np.abs(x[[r[0] for r in label_rows]] - wb_values), initial=0.0))
            if diff > 1e-8:
                warnings.append({"code": "selected_start_differs",
                                 "message": f"the selected start's parameters differ from the workbook by up to "
                                            f"{diff:.3g} (the workbook holds the polished fit)"})

    summary = sheets["Optimization Results"]
    num = pd.to_numeric(summary["Value"], errors="coerce")
    t["metrics"] = pd.DataFrame({"metric": summary["Metric"].astype(str), "value": num,
                                 "text": [None if pd.notna(n) else (None if pd.isna(v) else str(v))
                                          for n, v in zip(num, summary["Value"])]})

    tol = float(cfg.get("feasibility_tol", 1e-8))
    rows = []
    for gene, grp in alpha.groupby("mRNA", sort=False):
        r = abs(float(grp["Value"].sum()) - 1.0)
        rows.append(("alpha_sum", str(gene), r, tol, r <= tol))
    for tf, grp in beta.groupby("TF", sort=False):
        r = abs(float(grp["Value"].sum()) - 1.0)
        rows.append(("beta_sum", str(tf), r, tol, r <= tol))
    for g, tf, v in alpha[["mRNA", "TF", "Value"]].itertuples(index=False):
        r = max(0.0 - v, v - 1.0)
        if r > tol:
            rows.append(("alpha_bound", f"{g} {tf}", float(r), tol, False))
    for tf, p, v in beta[["TF", "PSite", "Value"]].itertuples(index=False):
        r = max(lower - v, v - upper)
        if r > tol:
            rows.append(("beta_bound", f"{tf} {_site(p) or 'TF'}", float(r), tol, False))
    t["constraint_checks"] = pd.DataFrame(rows, columns=["check", "label", "residual", "tolerance", "passed"])

    if "KKT Diagnostics" in sheets:
        k = sheets["KKT Diagnostics"]
        t["kkt_conditions"] = pd.DataFrame({"condition": k["condition"], "residual": k["residual"],
                                            "tolerance": k["tolerance"], "passed": k["passed"].astype(bool),
                                            "source": (run_config.get("kkt") or {}).get("source")})
    else:
        missing.append({"item": "table kkt_conditions", "reason": "the workbook has no KKT Diagnostics sheet"})
    if "KKT Multipliers" in sheets:
        km = sheets["KKT Multipliers"]
        t["kkt_multipliers"] = pd.DataFrame({"kind": km["kind"], "index": km["index"].astype(np.int64),
                                             "label": km["label"], "value": km["value"]})
    else:
        missing.append({"item": "table kkt_multipliers", "reason": "the workbook has no KKT Multipliers sheet"})
    if "Prediction Check" in sheets:
        pc = sheets["Prediction Check"]
        t["prediction_check"] = pd.DataFrame({"mrna": pc["mRNA"].astype(str), "min_prediction": pc["min_prediction"],
                                              "negative_points": pc["negative_points"].astype(np.int64),
                                              "negative": pc["negative"].astype(bool)})
    else:
        missing.append({"item": "table prediction_check", "reason": "the workbook has no Prediction Check sheet"})

    from tfopt.analysis import curve_similarity, network_readout
    cs = curve_similarity(observed, estimated, tp)
    t["curve_similarity"] = pd.DataFrame({"mrna": cs["mRNA"], "valid": cs["valid"].astype(bool),
                                          "has_missing_values": cs["has_missing_values"].astype(bool),
                                          "frechet": cs["frechet"], "frechet_rank": cs["frechet_rank"]})

    # The analyses re-read the series the run used: input1 and input3, unchanged since the run.
    inputs = _verified_inputs(run_config)
    tf_series = None
    if "input1" in inputs and "input3" in inputs:
        with _quiet():
            signal_tables, tf_series = _signal_tables(run_config, results_dir, inputs)
            readout = network_readout(results_dir, inputs["input1"], inputs["input3"])
        t.update(signal_tables)
        for w in readout.pop("warnings", pd.DataFrame({"warning": []}))["warning"]:
            warnings.append({"code": "analysis", "message": str(w)})
        for name, df in readout.items():
            t[name] = _analysis_table(name, df)
        if "edge_contributions" in readout and "knockout_effects" in readout:
            t.update(_network_tables(readout["edge_contributions"], readout["knockout_effects"]))
    else:
        for name in _INPUT_DEPENDENT:
            missing.append({"item": f"table {name}", "reason": "input1 or input3 not available or changed since "
                                                               "the run"})

    context = {"run_config": run_config, "workbook": workbook, "results_dir": results_dir, "params": params,
               "param_labels": labels, "start_ids": start_ids, "tf_series": tf_series, "time_points": tp,
               "missing": missing, "skipped": skipped, "warnings": warnings}
    return t, context


def _typed_table(name: str, df: pd.DataFrame, spec: dict) -> pa.Table:
    """Cast a DataFrame to the contract's columns and dtypes (extra columns are kept as inferred)."""
    df = df.reset_index(drop=True)
    arrays, fields = [], []
    for col in spec["columns"]:
        if col["name"] not in df.columns:
            raise ValueError(f"table {name}: column {col['name']} is missing")
        typ = _PA_TYPES[col["dtype"]]
        pylist = [None if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))) else v
                  for v in df[col["name"]].astype(object).tolist()]
        cast = {"string": str, "int64": int, "float64": float, "bool": bool}[col["dtype"]]
        pylist = [None if v is None else cast(v) for v in pylist]
        if not col["nullable"] and any(v is None for v in pylist):
            raise ValueError(f"table {name}: column {col['name']} has missing values but is not nullable")
        arrays.append(pa.array(pylist, type=typ))
        fields.append(pa.field(col["name"], typ, nullable=bool(col["nullable"])))
    for extra in [c for c in df.columns if c not in {x["name"] for x in spec["columns"]}]:
        arr = pa.array(df[extra].astype(object).where(df[extra].notna(), None).tolist())
        arrays.append(arr)
        fields.append(pa.field(str(extra), arr.type))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


_INPUT_TEXT = {"input1": "TF series the model read: accessions, minutes, linear fold changes",
               "input3": "mRNA series the model read: accessions, minutes, linear fold changes",
               "input4": "TF -> target edges taken from the network, with the sign of each edge",
               "input1_source": "input1 as given by the user", "input3_source": "input3 as given by the user",
               "data_source": "data.xlsx of the study folder, as given by the user",
               "ids": "id table (ptmweave map --key) as given by the user"}


def _write_starts(folder: Path, results_dir: Path, ctx, missing) -> None:
    """The fits of every start in the run-folder layout PhosKinTime reads (``General/multistart_params.npz`` with
    ``params`` in workbook order and ``start_id``, and ``General/multistart_summary.csv`` with ``rank``)."""
    files = [_find(results_dir, name) for name in ("multistart_params.npz", "multistart_summary.csv")]
    if None in files or "params" not in np.load(files[0]):
        missing.append({"item": "provenance/General", "reason": "the results folder has no per-start weights in "
                                                                "workbook order"})
        return
    folder.mkdir()
    for path in files:
        shutil.copy2(path, folder / path.name)


def _by_reference(rc) -> bool:
    """The network's edges stay out of the bundle: its licence, or the study's ``network_storage``, says so."""
    return bool(rc["network_provenance"]["licences"].get("no_redistribution")
                or (rc.get("study") or {}).get("network_storage") == "reference")


def _copy_network(folder: Path, rc, warnings) -> dict:
    """The network's provenance record; its files are copied if the licence allows it and they are unchanged."""
    record = dict(rc["network_provenance"], storage="reference", manifest=None)
    if _by_reference(rc):
        return record
    source = Path(rc["config"]["network"] or rc["network_folder"])
    files = record["files_sha256"]
    if not all((source / name).is_file() and _sha256(source / name) == digest for name, digest in files.items()):
        warnings.append({"code": "network_not_copied",
                         "message": "the network is not available or changed since the run; referenced by sha256"})
        return record
    folder.mkdir()
    for name in files:
        shutil.copy2(source / name, folder / name)
    return {**record, "storage": "copy", "manifest": "provenance/network/manifest.json"}


def _shared_paths(rc) -> dict:
    """The run's file paths as a bundle records them: {path as recorded, and its absolute form: path to write}.

    A bundle is made to be shared, so it names no folder of the user's computer, and the same study gives the same
    ``config_sha256`` anywhere. A path is written relative to the study folder, or without one to the folder that holds the
    results folder; a path outside that folder is reduced to its last part. run_config.json in the results folder
    keeps the full paths: the analyses read the inputs from them."""
    from tfopt.api import _PATH_FIELDS
    cfg = rc["config"]
    given = [cfg.get(k) for k in _PATH_FIELDS] + [i["path"] for i in rc["inputs"]] + [rc.get("network_folder")]
    if cfg.get("study"):
        base = Path(os.path.abspath(cfg["study"]))
        base = base.parent if base.is_file() else base
    else:
        base = Path(os.path.abspath(cfg["results_dir"])).parent
    shared = {str(base): "."}
    for path in filter(None, given):
        full = Path(os.path.abspath(path))
        shared[str(path)] = shared[str(full)] = (full.relative_to(base).as_posix() if full.is_relative_to(base)
                                                 else full.name)
    return shared


def _with_shared_paths(value, shared):
    """`value` (JSON) with every string that is one of the run's paths replaced as `shared` says."""
    if isinstance(value, dict):
        return {k: _with_shared_paths(v, shared) for k, v in value.items()}
    if isinstance(value, list):
        return [_with_shared_paths(v, shared) for v in value]
    return shared.get(value, value) if isinstance(value, str) and os.path.isabs(value) else value


def _record_with_shared_paths(rc, shared) -> dict:
    """run_config.json for the bundle. The path settings are replaced also where they were given relative."""
    from tfopt.api import _PATH_FIELDS
    rc = _with_shared_paths(rc, shared)
    rc["config"].update({k: shared.get(rc["config"][k], rc["config"][k]) for k in _PATH_FIELDS if rc["config"].get(k)})
    rc["inputs"] = [{**i, "path": shared.get(i["path"], i["path"])} for i in rc["inputs"]]
    if rc.get("network_folder"):
        rc["network_folder"] = shared.get(rc["network_folder"], rc["network_folder"])
    return rc


def _log_with_shared_paths(text: str, shared) -> str:
    """The log with the run's absolute paths replaced, the longest first."""
    for path in sorted(filter(os.path.isabs, shared), key=len, reverse=True):
        if path != os.sep:
            text = text.replace(path, shared[path])
    return text


def make_bundle(results_dir, out_dir=None, zip=False, max_input_bytes=DEFAULT_MAX_INPUT_BYTES) -> Path:
    """Write a run bundle for a results folder (the folder's own files are not changed).

    Args:
        results_dir (str | Path): A results folder written by ``tfopt.api.run`` or the command line.
        out_dir (str | Path | None): Bundle folder to write; default ``<results_dir>.tfopt`` next to it. It must
            not exist yet.
        zip (bool): Also write ``<bundle>.zip`` (the folder is kept); the zip path is returned.
        max_input_bytes (int): Inputs larger than this are referenced by sha256 instead of copied.

    Returns:
        Path: The bundle folder, or the zip file with ``zip=True``.

    Raises:
        FileExistsError: The bundle folder already exists.
    """
    from tfopt import __version__
    results_dir = Path(results_dir)
    out = Path(out_dir) if out_dir is not None else results_dir.parent / f"{results_dir.name}.tfopt"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new bundle folder")
    contract = load_contract()
    tables, ctx = build_tables(results_dir)
    rc = ctx["run_config"]
    shared = _shared_paths(rc)
    public = _record_with_shared_paths(rc, shared)   # what the bundle records; rc has the paths to read from
    missing, skipped, warnings = ctx["missing"], ctx["skipped"], ctx["warnings"]

    staging = out.with_name(out.name + f".partial-{uuid.uuid4().hex[:8]}")
    (staging / "provenance").mkdir(parents=True)
    files = []

    def record(path: Path, kind: str, **extra):
        files.append({"path": path.relative_to(staging).as_posix(), "sha256": _sha256(path),
                      "bytes": path.stat().st_size, "kind": kind, **extra})

    try:
        # provenance
        prov = staging / "provenance"
        shutil.copy2(ctx["workbook"], prov / ctx["workbook"].name)
        (prov / "run_config.json").write_text(json.dumps(public, indent=2, default=str))
        (prov / "config_resolved.json").write_text(json.dumps(public["config"], indent=2, default=str))
        diag = results_dir / "diagnostics.json"
        if diag.exists():
            shutil.copy2(diag, prov / "diagnostics.json")
        logs = sorted((results_dir / "logs").glob("*.log")) if (results_dir / "logs").exists() else []
        if logs:
            (prov / "logs").mkdir()
            for log in logs:
                text = _log_with_shared_paths(log.read_text(encoding="utf-8", errors="replace"), shared)
                (prov / "logs" / log.name).write_text(text, encoding="utf-8")
        else:
            missing.append({"item": "logs", "reason": "no log files in the results folder"})
        _write_starts(prov / "General", results_dir, ctx, missing)
        network = _copy_network(prov / "network", rc, warnings)
        by_reference = _by_reference(rc)
        if by_reference:
            warnings.append({"code": "network_by_reference",
                             "message": "the network's licence allows no redistribution (or its terms are unknown), or the study "
                                        "stores it by reference: its "
                                        "files and the edge table are referenced by sha256, not copied. The weight tables "
                                        "still name the TF -> target pairs of the fit; check the terms before sharing"})
        inputs, source_inputs = [], []
        for item in rc["inputs"]:
            src = Path(item["path"])
            given = item["name"].endswith("_source") or item["name"] == "ids"   # the user's file, not the model's table
            entry = {"name": item["name"].removesuffix("_source"), "sha256": item["sha256"], "bytes": int(item["bytes"]),
                     "description": _INPUT_TEXT[item["name"]], "copied": False}
            if by_reference and item["name"] == "input4":
                inputs.append(entry)
                continue
            if src.exists() and _sha256(src) == item["sha256"] and src.stat().st_size <= max_input_bytes:
                (prov / "inputs").mkdir(exist_ok=True)
                name = "data.xlsx" if item["name"] == "data_source" else f"{item['name']}.csv"
                shutil.copy2(src, prov / "inputs" / name)
                entry["copied"] = True
                entry["path"] = f"provenance/inputs/{name}"
            else:
                reason = ("larger than the copy limit" if src.exists() and src.stat().st_size > max_input_bytes
                          else "not available or changed since the run")
                warnings.append({"code": "input_not_copied",
                                 "message": f"{item['name']} {reason}; referenced by sha256"})
            (source_inputs if given else inputs).append(entry)
        for p in sorted(prov.rglob("*")):
            if p.is_file():
                record(p, "provenance")

        # tables
        (staging / "tables").mkdir()
        listed_missing = {m["item"] for m in missing}
        for name, spec in contract["tables"].items():
            if name not in tables:
                if f"table {name}" not in listed_missing:
                    missing.append({"item": f"table {name}", "reason": "not produced"})
                continue
            table = _typed_table(name, tables[name], spec)
            path = staging / "tables" / f"{name}.parquet"
            pq.write_table(table, path)
            record(path, "table", table=name, rows=table.num_rows,
                   columns=[{"name": f.name, "dtype": next((c["dtype"] for c in spec["columns"]
                                                            if c["name"] == f.name), str(f.type)),
                             "nullable": f.nullable} for f in table.schema])
        for name in sorted(set(tables) - set(contract["tables"])):
            skipped.append({"item": f"table {name}", "reason": f"not in contract {BUNDLE_SCHEMA}"})

        # arrays
        (staging / "arrays").mkdir()
        arr_path = staging / "arrays" / "multistart_params.npy"
        np.save(arr_path, np.asarray(ctx["params"], dtype=np.float64))
        record(arr_path, "array", array={"name": "multistart_params", "dtype": "float64",
                                         "shape": list(np.shape(ctx["params"])), "axes": ["start", "parameter"],
                                         "starts": [int(s) for s in ctx["start_ids"]]})

        # resim: what a viewer needs to recompute predictions under changed weights
        if ctx["tf_series"] is not None:
            (staging / "resim").mkdir()
            spec = contract["resim"]["tf_series"]
            path = staging / "resim" / "tf_series.parquet"
            table = _typed_table("tf_series", ctx["tf_series"], spec)
            pq.write_table(table, path)
            record(path, "resim", table="tf_series", rows=table.num_rows)
            baseline = (rc.get("baseline_share") or {}).get("enabled", False)
            model = {"equation": ("prediction_i(t) = transform(b_i + (1 - b_i) * sum_TF alpha_i,TF * (beta_TF,0 * "
                                  "X_TF(t) + sum_s beta_TF,s * S_TF,s(t)))") if baseline else
                                 ("prediction_i(t) = transform(sum_TF alpha_i,TF * (beta_TF,0 * X_TF(t) + "
                                  "sum_s beta_TF,s * S_TF,s(t)))"),
                     **({"baseline": "tables/edge_weights.parquet (mrna, baseline_share): b_i, the share of target "
                                     "i that does not change"} if baseline else {}),
                     "transform": rc["config"]["prediction_transform"],
                     "transforms": {"clip": "max(0, x)", "none": "x", "softplus": "log(1 + exp(x))"},
                     "alpha": "tables/edge_weights.parquet (mrna, tf, alpha)",
                     "beta": "tables/regulator_weights.parquet (tf, component, source, beta)",
                     "series": "resim/tf_series.parquet (tf, component, source, time, value); component null = "
                               "the TF-level term X_TF (input1 protein row, else input3 mRNA, as source says)",
                     "time_points": ctx["time_points"],
                     "constraints": {"alpha": "sum over an mRNA's TFs = 1, 0 <= alpha <= 1",
                                     "beta": "sum over a TF's components = 1, lower <= beta <= upper"}}
            path = staging / "resim" / "model.json"
            path.write_text(json.dumps(model, indent=2))
            record(path, "resim")
        else:
            missing.append({"item": "resim", "reason": "input1 or input3 not available or changed since the run"})

        git = rc.get("git") or {}
        cfg_json = json.dumps(public["config"], sort_keys=True, default=str).encode()
        seeds = rc.get("seeds", {})
        manifest = {
            "bundle_schema": BUNDLE_SCHEMA,
            "bundle_id": "tfopt-" + hashlib.sha256(cfg_json + rc["created_utc"].encode()).hexdigest()[:16],
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_created_utc": rc["created_utc"],
            "producer": {"tfopt_version": rc.get("tfopt_version", __version__), "git_commit": git.get("commit"),
                         "git_branch": git.get("branch"), "git_dirty": git.get("dirty"),
                         "repository": TFOPT_REPOSITORY, "doi": TFOPT_DOI, "bundle_writer_version": __version__},
            "workflows": ["local"],
            "model": {"model_id": "tfopt-local", "variant": rc["config"]["prediction_transform"],
                      "description": "TF weights alpha (mRNA <- TF) and TF-component weights beta (TF-level term "
                                     f"and phosphosites), fitted by {rc['config']['method']}"},
            "config": public["config"],
            "config_sha256": hashlib.sha256(cfg_json).hexdigest(),
            "parameter_order_sha256": hashlib.sha256("\n".join(ctx["param_labels"]).encode()).hexdigest(),
            "seeds": {"start_seed": int(seeds.get("start_seed", rc["config"]["start_seed"])),
                      "base_seed": int(rc["config"]["seed"]),
                      "starts": [int(s) for s in seeds.get("multistart", [])]},
            "selected_start": int(rc["selected_start"]),
            "network_provenance": network,
            "identifiers": rc["identifiers"],
            "time": rc["time"],
            "values": rc["values"],
            "weight_signs": rc["weight_signs"],
            **({"study": rc["study"]} if rc.get("study") else {}),
            **({"tf_data": rc["tf_data"]} if rc.get("tf_data") else {}),
            "inputs": inputs, "source_inputs": source_inputs,
            "files": sorted(files, key=lambda f: f["path"]),
            "missing": missing,
            "skipped": skipped,
            "warnings": warnings,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    if zip:
        zpath = out.with_name(out.name + ".zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, (Path(out.name) / p.relative_to(out)).as_posix())
        return zpath
    return out
