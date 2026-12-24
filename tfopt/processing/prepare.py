"""From the declared input files to the tables the model reads.

The fit, the analyses and the run bundle read one form only: canonical ids, time columns in minutes, linear fold
changes and the TF → target edges of a network. ``prepare_inputs`` makes that form from the user's files and their
declarations, and records every conversion. Nothing is assumed: the time unit and the kind of value are declared, an
entity without a canonical id is listed and left out, and an intensity needs a declared reference time.

Value types (PhosKinTime CONTRACTS.md section 3): ``linear_fc`` is taken as it is, ``log2_fc`` becomes ``2 ** v``,
``intensity`` becomes ``v / v(baseline)`` per series, and ``log2_intensity`` is ``2 ** v`` treated as an intensity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tfopt.processing.ids import UNRESOLVED_COLUMNS, read_ids, resolve, site_id
from tfopt.processing.ptmweave_net import read_network, tf_edges
from tfopt.processing.timecols import (check_header, format_time, parse_time_header, time_columns, to_minutes,
                                       unit_name)

#: The declared kinds of value and the spellings accepted for them.
VALUE_NAMES = {"linear_fc": ("linear_fc", "fc", "fold_change", "linear", "linear fc"),
               "log2_fc": ("log2_fc", "log2fc", "log2_fold_change", "log2_ratio", "log2 fc"),
               "intensity": ("intensity", "linear_intensity"),
               "log2_intensity": ("log2_intensity", "log2intensity", "log2 intensity")}
VALUE_TYPES = tuple(VALUE_NAMES)
_VALUE = {alias: name for name, aliases in VALUE_NAMES.items() for alias in aliases}
#: Status of a series left out because its reference value is missing or zero (not an id status).
NO_REFERENCE = "no_reference"
#: Status of a study's series left out because it has no value at some time (not an id status).
INCOMPLETE = "incomplete"
#: The two data files; a declaration may differ between them.
DATA_INPUTS = ("input1", "input3")
#: Columns of a data file that are not times: identifiers and display.
_META = {"input1": ("GeneID", "Psite", "ptm_id", "gene"), "input3": ("GeneID", "ptm_id", "gene")}
INPUT4_MESSAGE = ("input4 (Source, Target) is the legacy edge table and is not read by a run. Give a ptmweave network "
                  "folder (network = \"...\"), or convert the table once with: tfopt convert-input4 input4.csv --ids "
                  "ids.csv --out network")


def value_type_name(value_type) -> str:
    """The canonical name of a value type; none is assumed.

    Raises:
        ValueError: The type is missing or unknown.
    """
    name = _VALUE.get(str(value_type).strip().lower()) if value_type is not None else None
    if name is None:
        raise ValueError(f"value_type must be declared as one of {', '.join(VALUE_TYPES)}, got {value_type!r}; nothing is "
                         "assumed about the values")
    return name


def per_input(value, name) -> dict:
    """A declaration for each data file: one value for both, or a table / ``"input1=min, input3=h"`` naming each.

    Raises:
        ValueError: A name other than input1 and input3.
    """
    if isinstance(value, str) and "=" in value:
        value = dict((part.strip() for part in item.split("=", 1)) for item in value.split(","))
    if isinstance(value, dict):
        unknown = set(value) - set(DATA_INPUTS)
        if unknown:
            raise ValueError(f"{name}: unknown input(s) {', '.join(sorted(unknown))}; name {' and '.join(DATA_INPUTS)}")
        return {k: value.get(k) for k in DATA_INPUTS}
    return {k: value for k in DATA_INPUTS}


def declarations(time_unit, value_type, baseline=None) -> dict:
    """``{input: {time_unit, value_type, baseline}}``, checked. The baseline is in the file's own time unit.

    Raises:
        ValueError: A missing or unknown unit or value type, or an intensity without a baseline.
    """
    units, types, bases = (per_input(v, n) for v, n in ((time_unit, "time_unit"), (value_type, "value_type"),
                                                       (baseline, "baseline")))
    out = {}
    for name in DATA_INPUTS:
        try:
            unit, kind = unit_name(units[name]), value_type_name(types[name])
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
        base = bases[name]
        base = None if base is None or str(base).strip() == "" else float(base)
        if kind.endswith("intensity") and base is None:
            raise ValueError(f"{name}: value_type {kind} needs a baseline (the reference time, in {unit}, each series is "
                             "divided by)")
        out[name] = {"time_unit": unit, "value_type": kind, "baseline": base if kind.endswith("intensity") else None}
    return out


@dataclass
class Prepared:
    """The tables the model reads, and the record of how they were made.

    Attributes:
        input1 (DataFrame): ``GeneID`` (accession), ``Psite``, one column per time in minutes; linear fold changes.
        input3 (DataFrame): ``GeneID`` (accession) and the time columns.
        input4 (DataFrame): ``Source``, ``Target`` (accessions) and ``Sign``.
        genes (dict): accession -> gene symbol, for display only.
        entities (DataFrame): ``table, input, id, gene`` of every row used.
        unresolved (DataFrame): ``table, input, status, reason`` of every row left out.
        network (dict): the provenance record of the network.
        time (dict), values (dict): the declarations and times of the data files.
        ms_time_points, time_points (list): the times of input1 and input3 in minutes.
        study (dict | None): the record of the study folder the tables come from.
        sources (dict): the files the user gave, by name, for provenance.
        network_folder (Path | None): the folder the network was read from.
        gaps (list[dict]): the series without a value at some time: ``input``, ``label``, ``accession``, ``psite``,
            ``times_min`` and ``filled`` (else the series is left out).
    """

    input1: pd.DataFrame
    input3: pd.DataFrame
    input4: pd.DataFrame
    genes: dict
    entities: pd.DataFrame
    unresolved: pd.DataFrame
    network: dict
    time: dict
    values: dict
    ms_time_points: list
    time_points: list
    study: dict | None = None
    sources: dict = field(default_factory=dict)
    network_folder: Path | None = None
    gaps: list = field(default_factory=list)

    def write(self, folder) -> dict:
        """Write input1.csv, input3.csv and input4.csv into ``folder``; returns their paths."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in ("input1", "input3", "input4"):
            paths[name] = folder / f"{name}.csv"
            getattr(self, name).to_csv(paths[name], index=False)
        return paths


def _read(source, name) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    check_header(source)
    return pd.read_csv(source, dtype={"GeneID": str, "Psite": str, "ptm_id": str, "gene": str})


def _linear(values, times, kind, baseline):
    """Values as linear fold changes, and the rows whose reference is unusable."""
    if kind.startswith("log2"):
        values = np.exp2(values)
    if not kind.endswith("intensity"):
        return values, np.zeros(len(values), dtype=bool)
    at = [k for k, t in enumerate(times) if np.isclose(t, baseline, rtol=1e-9, atol=1e-12)]
    if not at:
        raise ValueError(f"the baseline {baseline:g} is not one of the measured times {times}")
    ref = values[:, at[0]]
    bad = ~np.isfinite(ref) | (ref == 0)
    return values / np.where(bad, 1.0, ref)[:, None], bad


def fill_series(values, times):
    """A series with its gaps filled by PCHIP in time, or None if a gap is not between two measured times.

    ``values`` are linear fold changes. Measured values are returned unchanged; nothing is extrapolated.
    """
    values, times = np.asarray(values, dtype=float), np.asarray(times, dtype=float)
    ok = np.isfinite(values)
    if len(values) < 2 or not (ok[0] and ok[-1]):
        return None
    from scipy.interpolate import PchipInterpolator
    return np.where(ok, values, PchipInterpolator(times[ok], values[ok])(times))


def _data_table(source, name, decl, table, fill_gaps=False):
    """One data file in the model's form: ``(frame, times, minutes, entities, unresolved, gaps)``."""
    raw = _read(source, name)
    ids = [c for c in _META[name] if c in raw.columns]
    for column in ("GeneID", "Psite") if name == "input1" else ("GeneID",):
        if column not in raw.columns:
            raise ValueError(f"{name}: missing column {column}")
    if raw["GeneID"].isna().any() or raw["GeneID"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name}: a row has no GeneID")
    cols = time_columns(raw.columns, ids, time_unit=decl["time_unit"], what=name)
    times = [parse_time_header(c) for c in cols]
    minutes = [to_minutes(t, decl["time_unit"]) for t in times]
    try:
        # A copy: fill_gaps writes into it, and under copy-on-write (pandas 3) to_numpy can return a read-only view.
        values, bad = _linear(raw[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True), times,
                              decl["value_type"], decl["baseline"])
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    psites = raw["Psite"].fillna("").astype(str).str.strip() if name == "input1" else [""] * len(raw)
    symbols = raw["gene"] if "gene" in raw else [None] * len(raw)
    ptm_ids = raw["ptm_id"] if "ptm_id" in raw else [None] * len(raw)
    rows, entities, unresolved, owner, gaps = [], [], [], {}, []
    for k, (gene, psite, symbol, ptm_id) in enumerate(zip(raw["GeneID"].astype(str).str.strip(), psites, symbols, ptm_ids)):
        label = f"{gene} {psite}".strip()
        r = resolve(gene, psite, table=table, ptm_id=ptm_id)
        if r["status"] == "ok" and bad[k]:
            r = {**r, "id": None, "status": NO_REFERENCE, "reason": "no finite, non-zero value at the baseline"}
        if r["id"] is None:
            unresolved.append((name, label, r["status"], r["reason"]))
            continue
        if owner.setdefault(r["id"], label) != label:
            raise ValueError(f"{name}: {owner[r['id']]!r} and {label!r} reach one id, {r['id']}; keep one of them")
        shown = r["gene"] or (str(symbol).strip() if symbol is not None and pd.notna(symbol) else None) or \
            (gene if gene != r["accession"] else None)
        entities.append((name, label, r["id"], shown))
        rows.append((k, r["accession"], r["psite"]))
        if fill_gaps and not np.isfinite(values[k]).all():
            filled = fill_series(values[k], minutes)
            if filled is not None:            # else the missing value is reported as an error, as without fill_gaps
                gaps.append({"input": name, "label": label, "accession": r["accession"], "psite": r["psite"] or "",
                             "times_min": [t for t, v in zip(minutes, values[k]) if not np.isfinite(v)], "filled": True})
                values[k] = filled
    if not rows:
        first = unresolved[0] if unresolved else None
        raise ValueError(f"{name}: no row has a canonical id" + (f" (first: {first[1]!r}, {first[3]})" if first else "")
                         + ". Write the entity table with `tfopt ids-input` and map it with `ptmweave map --key`")
    frame = pd.DataFrame(values[[k for k, *_ in rows]], columns=[format_time(t) for t in minutes])
    if name == "input1":
        frame.insert(0, "Psite", [p for *_, p in rows])
    frame.insert(0, "GeneID", [a for _, a, _ in rows])
    return frame, times, minutes, entities, unresolved, gaps


def prepare_inputs(input1, input3, network, *, ids=None, time_unit=None, value_type=None, baseline=None,
                   fill_gaps=False) -> Prepared:
    """Read the declared inputs and convert them to the model's form (see the module text).

    Args:
        input1 (str | Path | DataFrame): TF proteins and phosphosites: ``GeneID``, ``Psite`` and one column per time.
        input3 (str | Path | DataFrame): mRNA: ``GeneID`` and one column per time.
        network (str | Path): A ``ptmweave-network/1`` folder with ``tf->gene`` edges.
        ids (str | Path | None): Output of ``ptmweave map --key``; needed when ``GeneID`` is not an accession.
        time_unit, value_type, baseline: The declarations, for both files or per file (``per_input``).
        fill_gaps (bool): Fill gaps of input1 between two measured times (``fill_series``). input3 is never filled: its
            values are what the model is fitted to.

    Raises:
        ValueError: A missing declaration, a positional or unreadable header, two rows of one id, an unusable network,
            or a file without a single canonical id.
    """
    if network is None:
        raise ValueError("a network is required: network = \"<folder>\" (ptmweave-network/1). " + INPUT4_MESSAGE)
    decl = declarations(time_unit, value_type, baseline)
    table = None if ids is None else read_ids(ids)
    d1, t1, m1, e1, u1, gaps = _data_table(input1, "input1", decl["input1"], table, fill_gaps)
    d3, t3, m3, e3, u3, _ = _data_table(input3, "input3", decl["input3"], table)
    given = {k: Path(v) for k, v in (("input1", input1), ("input3", input3), ("ids", ids))
             if v is not None and not isinstance(v, pd.DataFrame)}
    return assemble((d1, m1), (d3, m3), read_network(network), decl, e1 + e3, u1 + u3, times={"input1": t1, "input3": t3},
                    sources=given, network_folder=Path(network), gaps=gaps)


def assemble(data1, data3, net, decl, entities, unresolved, *, times=None, study=None, sources=None,
             network_folder=None, gaps=None) -> Prepared:
    """Put the two converted data tables and the network together.

    Args:
        data1, data3 (tuple): ``(table, times in minutes)`` of input1 and input3.
        net (dict): ``read_network``'s result.
        decl (dict): per input ``time_unit``, ``value_type`` and ``baseline``.
        entities, unresolved (list): rows of ``Prepared.entities`` and ``Prepared.unresolved``.
        times (dict | None): the times as declared, per input (None: a study, whose record has them per sheet).
        study, sources, network_folder, gaps: As in `Prepared`.
    """
    (d1, m1), (d3, m3) = data1, data3
    # Files in different units can give one time two float values (0.1 h, 6 min): input3's is used for both.
    snapped = [next((r for r in m3 if np.isclose(t, r, rtol=1e-9, atol=1e-12)), t) for t in m1]
    if snapped != m1:
        d1 = d1.rename(columns=dict(zip(map(format_time, m1), map(format_time, snapped))))
        m1 = snapped
    edges, symbols, record = tf_edges(net)
    if edges.empty:
        raise ValueError(f"network {network_folder}: no tf->gene edge")
    entities = pd.DataFrame(entities, columns=["table", "input", "id", "gene"])
    genes = {i.split("-")[0]: g for i, g in zip(entities["id"], entities["gene"]) if g}
    genes = {**genes, **symbols}     # one symbol per accession: the network's, where it has one
    entities["gene"] = [genes.get(i.split("-")[0]) for i in entities["id"]]
    time = {"input_layout": "named_times/1"}
    values = {"fitted_scale": "linear_fc"}
    for name, minutes in (("input1", m1), ("input3", m3)):
        time[name] = {"time_unit": decl[name]["time_unit"] if times else "min", "times": times[name] if times else minutes,
                      "times_min": minutes}
        values[name] = {**{k: decl[name][k] for k in ("value_type", "baseline")},
                        "no_reference": [u[1] for u in unresolved if u[0] == name and u[2] == NO_REFERENCE]}
    return Prepared(d1, d3, edges, genes, entities, pd.DataFrame(unresolved, columns=UNRESOLVED_COLUMNS), record, time,
                    values, m1, m3, study, sources or {}, network_folder, gaps or [])


def entity_id(accession, psite=None) -> str:
    """The canonical id of a weight's row (``site_id``); a label that is no phosphosite has none (None)."""
    try:
        return site_id(accession, psite)
    except ValueError:
        return None
