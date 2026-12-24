"""Read a PhosKinTime study folder as the one input of a run.

```
my_study/
  data.xlsx       # sheets mrna, protein, phospho (one column per time) and meta (time_unit, value_type, baseline)
  network/        # a ptmweave network (ptmweave-network/1); its tf->gene edges are fitted
  ids.csv         # optional, with ids_input.csv: ids of the entities given by name
  tfopt.toml      # optional: TFOpt's settings ([tfopt])
  config.toml     # optional: PhosKinTime's; TFOpt reads its [study] table
  mechanism.toml  # optional: its [[observables]] say which sheet feeds which layer
```

The layout and its rules are PhosKinTime's (CONTRACTS.md sections 1 to 5; read from its files, not imported), so one
folder feeds both tools. TFOpt only reads these files. Where the two models differ, TFOpt fits one series per TF
component and target, so:

- replicates are averaged, after each is converted to linear fold changes;
- a study of several conditions needs the condition to fit;
- a series without a value at each time of its layer is left out and listed, as is a row of a ``state`` series;
- protein and phospho must be measured at the same times (they are one MS grid);
- a study without a network is refused.

A layer may come from a ptmcurve bundle (``[[observables]] bundle = "<folder>"``, formats 2 and 3) by the rules of
PhosKinTime's ``study/sources.py`` ``read_ptmcurve`` (read from its files, not imported): the raw observations of
``observations.csv`` with ``used = true``, never the smooth curve (``curves.csv``); ``metadata.json`` ``dataset``
declares ``time_unit`` and ``value_type``; the reference time of an intensity is ``contrasts.csv`` ``ref_time``, else
``metadata.json`` ``statistics.ref_time`` (null: each series' first time). Each row's id is its ``ptm_id`` (a site layer)
or ``protein`` (format 3), else ``ids.csv`` in the bundle (format 2, ``ptmweave map --key site_id``), else ``site_id``
itself; a row without one is left out and listed. A technical replicate is the replicate ``<replicate>.<tech>``.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from tfopt.processing.ids import STATUSES, is_accession, is_numbered_isoform, parse_id
from tfopt.processing.timecols import format_time as _header
from tfopt.processing.prepare import INCOMPLETE, NO_REFERENCE, Prepared, assemble, fill_series, value_type_name
from tfopt.processing.ptmweave_net import read_network, sha256
from tfopt.processing.timecols import format_time, parse_time_header, time_columns, to_minutes, unit_name

CONFIG, MECHANISM, DATA, NETWORK = "config.toml", "mechanism.toml", "data.xlsx", "network"
IDS_INPUT, IDS = "ids_input.csv", "ids.csv"
#: TFOpt's own settings in a study folder.
SETTINGS = "tfopt.toml"
IDS_COLUMNS = ["protein", "gene", "residue", "position", "ptm"]
REFERENCE = "network_reference.json"
#: Layers of a study, whether their rows are sites, and the model's table they go to.
LAYERS = {"mrna": False, "protein": False, "phospho": True}
TABLE_OF = {"mrna": "input3", "protein": "input1", "phospho": "input1"}
_RESERVED = ("meta", "conditions")
_ID_COLUMNS = ("protein", "gene", "residue", "position", "site", "ptm", "ptm_id", "condition", "replicate", "state",
               "sd")
_PHOSPHO = ("phospho", "phosphorylation", "p", "ph", "phosphorylated")
_DECLARED = ("time_unit", "value_type", "baseline")
#: ptmcurve bundle formats read (ptmcurve 0.4.0 writes 2, 0.5.0 writes 3), as PhosKinTime reads them.
BUNDLE_FORMATS = (2, 3)
_BUNDLE_FILES = ("observations.csv", "metadata.json", "contrasts.csv", IDS)


class StudyError(ValueError):
    """A study folder that cannot be read unambiguously."""


def _clean(v) -> str:
    text = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    return "" if text in ("nan", "None", "NaN") else text


def _ptm(v) -> str:
    text = _clean(v).lower()
    return "phospho" if text in _PHOSPHO else text


def _toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise StudyError(f"{path}: {exc}") from None


def _inside(root: Path, value, what: str) -> Path:
    path = (root / str(value)).resolve()
    if root not in (path, *path.parents):
        raise StudyError(f"[study] {what} = {value!r} points outside the study folder")
    if not path.exists():
        raise StudyError(f"[study] {what} = {value!r}: {path} not found")
    return path


def study_root(path) -> Path:
    """The study folder of a path (the folder, or its config.toml)."""
    root = Path(path).expanduser().resolve()
    root = root.parent if root.is_file() else root
    if not root.is_dir():
        raise StudyError(f"study folder {root} not found")
    return root


def _layout(root: Path) -> dict:
    """The study's files and the sheet of each layer."""
    config = root / CONFIG
    st = (_toml(config).get("study") if config.is_file() else None) or {}
    data = _inside(root, st["data"], "data") if "data" in st else root / DATA
    if not data.is_file():
        raise StudyError(f"{root}: no {DATA}. A study folder has {DATA} (sheets mrna, protein, phospho and meta) and "
                         f"{NETWORK}/")
    mechanism = _inside(root, st["mechanism"], "mechanism") if "mechanism" in st else root / MECHANISM
    entries = (_toml(mechanism).get("observables") if mechanism.is_file() else None) or [{"layer": k} for k in LAYERS]
    book = pd.ExcelFile(data)
    layers = {}
    for e in entries:
        layer = e.get("layer")
        if layer not in LAYERS or layer in layers:
            raise StudyError(f"{mechanism.name} [[observables]]: layer {layer!r} is "
                             + ("given twice" if layer in layers else f"not one of {', '.join(LAYERS)}"))
        if "bundle" in e:
            if "sheet" in e:
                raise StudyError(f"{mechanism.name} [[observables]] layer {layer!r}: sheet and bundle; a layer has one "
                                 "source")
            if layer in book.sheet_names:
                raise StudyError(f"layer {layer!r}: bundle {e['bundle']!r} and a sheet {layer!r} in {data.name}; one "
                                 "source per layer (rename or remove the sheet)")
            path = (root / str(e["bundle"])).resolve()
            if root not in path.parents:
                raise StudyError(f"[[observables]] {layer} bundle {e['bundle']!r} points outside the study folder")
            if not path.is_dir():
                raise StudyError(f"[[observables]] {layer} bundle {e['bundle']!r}: {path} not found")
            layers[layer] = {"bundle": str(e["bundle"]), "path": path, "where": e.get("where") or {}}
            continue
        sheet = e.get("sheet", layer)
        if sheet in _RESERVED:
            raise StudyError(f"layer {layer!r}: sheet {sheet!r} is reserved")
        if sheet not in book.sheet_names:
            if "sheet" in e:
                raise StudyError(f"{mechanism.name} [[observables]] layer {layer!r}: {data.name} has no sheet {sheet!r}")
            continue
        if sheet in [v.get("sheet") for v in layers.values()]:
            raise StudyError(f"sheet {sheet!r} feeds two layers")
        layers[layer] = {"sheet": sheet, "where": e.get("where") or {}}
    used = [v["sheet"] for v in layers.values() if "sheet" in v]
    stray = [s for s in book.sheet_names if s not in used and s not in _RESERVED]
    if stray:
        raise StudyError(f"{data.name}: sheet(s) {', '.join(stray)} feed no layer. The sheets are mrna, protein and phospho "
                         f"(or those {MECHANISM} names), meta and conditions")
    if "mrna" not in layers:
        raise StudyError(f"{data.name}: no mrna sheet; TFOpt fits the mRNA of the targets")
    if len(layers) == 1:
        raise StudyError(f"{data.name}: neither a protein nor a phospho sheet; TFOpt needs the series of the TFs")
    declared = st.get("sources") or {}
    for name in declared:
        if name not in used and name not in [v.get("bundle") for v in layers.values()]:
            raise StudyError(f"[study.sources.{name}]: no layer reads {name!r}")
    if str(st.get("network", "")).strip().lower() == "none":
        raise StudyError("the study has no network ([study] network = \"none\"); TFOpt fits the network's tf->gene edges")
    network = _inside(root, st["network"], "network") if "network" in st else root / NETWORK
    if not network.is_dir():
        raise StudyError(f"{root}: no {NETWORK}/ folder (a ptmweave network); TFOpt fits its tf->gene edges")
    return {"root": root, "name": str(st.get("name") or root.name), "study": st, "data": data, "book": book,
            "config": config if config.is_file() else None, "mechanism": mechanism if mechanism.is_file() else None,
            "layers": layers, "declared": declared, "network": network}


def _sheet(book, sheet: str, label: str) -> pd.DataFrame:
    """A sheet with its header as text. The header is read as cells: pandas would rename a second ``0`` to ``0.1``."""
    raw = pd.read_excel(book, sheet_name=sheet, header=None, dtype=object)  # ExcelFile.parse: deprecated in pandas 3
    if raw.empty:
        raise StudyError(f"{label}: the sheet is empty")
    raw = raw.loc[:, raw.notna().any(axis=0)]
    names = []
    for c in raw.iloc[0]:
        text = _clean(c)
        name = text.lower().replace(" ", "_")
        names.append(name if name in _ID_COLUMNS or sheet == "meta" else text)
    if "" in names:
        raise StudyError(f"{label}: a column with values has no header")
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise StudyError(f"{label}: column(s) {', '.join(twice)} appear more than once")
    out = raw.iloc[1:].copy()
    out.columns = names
    return out[out.notna().any(axis=1)]


def _meta(layout) -> dict:
    book, data = layout["book"], layout["data"]
    if "meta" not in book.sheet_names:
        return {}
    label = f"{data.name} sheet 'meta'"
    meta = _sheet(book, "meta", label)
    if "sheet" not in meta.columns:
        raise StudyError(f"{label}: needs a 'sheet' column")
    unknown = sorted(set(meta.columns) - {"sheet", "doc", *_DECLARED})
    if unknown:
        raise StudyError(f"{label}: unknown column(s) {', '.join(unknown)}")
    out = {}
    for r in meta.to_dict("records"):
        name = _clean(r["sheet"])
        if not name:
            continue
        if name in out:
            raise StudyError(f"{label}: sheet {name!r} is declared twice")
        if name not in book.sheet_names:
            raise StudyError(f"{label} declares sheet {name!r}, which the file does not have")
        out[name] = {k: r.get(k) for k in _DECLARED}
    return out


def _baseline(v):
    if isinstance(v, dict):  # per series, {(id, condition): time} (a ptmcurve bundle's contrasts.csv)
        return {k: float(t) for k, t in v.items()}
    if str(v).strip().lower() == "first":
        return "first"
    return float(v)


def _declaration(label: str, **places) -> dict:
    """One declaration of a sheet from its places; they must agree, and nothing is assumed."""
    read = {"time_unit": unit_name, "value_type": value_type_name, "baseline": _baseline}
    out, by = {}, {}
    for place, given in places.items():
        for key, value in (given or {}).items():
            if key not in read or _clean(value) == "":
                continue
            try:
                v = read[key](value)
            except (TypeError, ValueError) as exc:
                raise StudyError(f"{label} ({place}) {key}: {exc}") from None
            if out.setdefault(key, v) != v:
                raise StudyError(f"{label}: {key} is {out[key]!r} in {by[key]} and {v!r} in {place}")
            by.setdefault(key, place)
    for key in ("time_unit", "value_type"):
        if key not in out:
            raise StudyError(f"{label}: no {key} declared. Give it in the meta sheet (columns sheet, time_unit, value_type, "
                             "baseline); nothing is assumed")
    if out["value_type"].endswith("intensity"):
        if "baseline" not in out:
            raise StudyError(f"{label}: value_type {out['value_type']} needs a baseline (the reference time, or \"first\")")
    else:
        out["baseline"] = None
    return out


def _site_cells(rec: dict, label: str) -> dict:
    """``site`` (S15 or S_15) as residue and position."""
    if "site" not in rec:
        return rec
    rec = dict(rec)
    text = _clean(rec.pop("site")).replace("_", "")
    if text and text[0].isalpha() and text[1:].isdigit():
        rec.update(residue=text[0], position=text[1:])
    elif not _clean(rec.get("ptm_id")):
        raise StudyError(f"{label}: site {text!r} is not like S15 or S_15")
    return rec


def _position(v) -> str:
    text = _clean(v)
    try:
        return str(int(float(text))) if text and float(text).is_integer() else text
    except ValueError:
        return text


def _key(rec: dict, site: bool) -> tuple:
    """The entity of a row as ids_input.csv lists it."""
    head = (_clean(rec.get("protein")), _clean(rec.get("gene")))
    return (*head, _clean(rec.get("residue")).upper(), _position(rec.get("position")), _clean(rec.get("ptm"))) if site \
        else (*head, "", "", "")


def _rows(layout, layer: str):
    """The rows of a layer's sheet that ``where`` selects: ``(records, row numbers, time columns, frame, label)``."""
    spec, site = layout["layers"][layer], LAYERS[layer]
    if "bundle" in spec:
        return _bundle_rows(spec, site)
    label = f"{layout['data'].name} sheet {spec['sheet']!r}"
    frame = _sheet(layout["book"], spec["sheet"], label)
    if "protein" not in frame.columns and "ptm_id" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "protein"})
    if "site" in frame.columns and {"residue", "position"} & set(frame.columns):
        raise StudyError(f"{label}: give a site as 'site' or as 'residue' and 'position', not both")
    for column, want in spec["where"].items():
        name = str(column).strip().lower().replace(" ", "_")
        if name not in frame.columns:
            raise StudyError(f"{label}: where names the column {column!r}, which the sheet does not have")
        text = _ptm if name == "ptm" else _clean
        wanted = {text(w) for w in (want if isinstance(want, (list, tuple)) else [want])}
        frame = frame[frame[name].map(text).isin(wanted)]
    ids = [c for c in frame.columns if c in _ID_COLUMNS]
    try:
        times = time_columns(frame.columns, ids, what=label)
    except ValueError as exc:
        raise StudyError(str(exc)) from None
    numbers = [int(i) + 1 for i in frame.index]
    records = [_site_cells(r, f"{label} row {n}") if site else r
               for n, r in zip(numbers, frame[ids].to_dict("records"))]
    return records, numbers, times, frame, label


def _reference_time(folder: Path, meta: dict, label: str):
    """The reference time of a bundle's values: one time, ``"first"``, ``{(site_id, condition): time}`` or None."""
    con = folder / "contrasts.csv"
    if con.is_file():
        c = pd.read_csv(con, usecols=["site_id", "condition", "ref_time"], dtype={"site_id": str, "condition": str},
                        keep_default_na=False)
        c["ref_time"] = pd.to_numeric(c["ref_time"], errors="coerce")
        per = c.groupby(["site_id", "condition"])["ref_time"].agg(["nunique", "first"])
        if (per["nunique"] > 1).any():
            raise StudyError(f"{label}: contrasts.csv gives a series several ref_time values")
        times = set(per["first"].astype(float))
        if len(times) == 1:
            return float(times.pop())
        return {(str(k[0]), _clean(k[1]) or "default"): float(v) for k, v in per["first"].items()}
    stats = meta.get("statistics")
    if isinstance(stats, dict) and "ref_time" in stats:
        return "first" if stats["ref_time"] is None else float(stats["ref_time"])
    return None


def _bundle_ids(folder: Path, obs: pd.DataFrame, meta: dict, site: bool, label: str):
    """``({site_id: canonical id or None}, {site_id: (status, reason)} of those without one, where read)``."""
    sids, missing = list(pd.unique(obs["site_id"])), {}
    if "ptm_id" in obs.columns:  # format 3
        col = "ptm_id" if site else "protein"
        per = obs.groupby("site_id", sort=False)[col].agg(lambda v: sorted({_clean(x) for x in v}))
        unresolved = (meta.get("identifiers") or {}).get("unresolved") or {}
        why = ", ".join(f"{k} {v}" for k, v in sorted(unresolved.items())) or "not stated"
        out, seen = {}, {}
        for sid in sids:
            vals = [v for v in per[sid] if v]
            if len(vals) > 1:
                raise StudyError(f"{label}: site_id {sid!r} has several {col} values {vals}")
            if not vals and not site and is_accession(sid):
                vals = [sid]  # a protein layer keyed on its accession
            out[sid] = vals[0] if vals else None
            if out[sid] is None:
                missing[sid] = ("unresolved", f"no {col} in the bundle (metadata.json identifiers.unresolved: {why})")
            elif out[sid] in seen:
                raise StudyError(f"{label}: site_ids {seen[out[sid]]!r} and {sid!r} share {col} {out[sid]!r}; keep one "
                                 "of them in ptmcurve's input")
            else:
                seen[out[sid]] = sid
        return out, missing, "ptm_id"
    ids_file = folder / IDS
    if ids_file.is_file():  # format 2 with ptmweave map --key site_id
        t = pd.read_csv(ids_file, dtype=str, keep_default_na=False)
        need = {"site_id", "id", "status", "reason"} | ({"input"} if site else set())
        if need - set(t.columns):
            raise StudyError(f"{label}: {IDS} lacks {sorted(need - set(t.columns))}; it is ptmweave map --key site_id "
                             "output (ptmweave >= 0.2.1)")
        unknown = sorted(set(t["status"]) - set(STATUSES))
        if unknown:
            raise StudyError(f"{label} {IDS}: unknown status {unknown[0]!r}; known: {', '.join(STATUSES)}")
        absent, extra = sorted(set(sids) - set(t["site_id"])), sorted(set(t["site_id"]) - set(sids))
        dup = sorted(t.loc[t["site_id"].duplicated(), "site_id"])
        if absent or extra or dup:
            raise StudyError(f"{label}: {IDS} must list every site_id of observations.csv once ({len(absent)} missing, "
                             f"{len(extra)} not in the data, {len(dup)} repeated; e.g. {(absent or extra or dup)[0]!r})")
        out = {}
        for r in t.to_dict("records"):
            ok = r["status"] == "ok" and _clean(r["id"])
            iso = site and ok and is_numbered_isoform(str(r.get("input", "")).strip().split(" ")[0])
            out[r["site_id"]] = _clean(r["id"]) if ok and not iso else None
            if iso:
                missing[r["site_id"]] = ("isoform", "a site on a numbered isoform has no id")
            elif not ok:
                missing[r["site_id"]] = (r["status"] if r["status"] != "ok" else "unknown", _clean(r["reason"]) or "")
        return out, missing, "ids.csv"
    return {sid: sid for sid in sids}, missing, "site_id"


def _bundle_rows(spec: dict, site: bool):
    """The raw observations of a ptmcurve bundle as the rows of a sheet: one record per (site_id, condition, replicate),
    one column per time. Sets ``spec["declared"]`` (metadata.json) and ``spec["record"]``."""
    folder = spec["path"]
    label = f"ptmcurve bundle {spec['bundle']}"
    if "declared" in spec:
        return spec["rows"]
    for name in ("observations.csv", "metadata.json"):
        if not (folder / name).is_file():
            raise StudyError(f"{label}: {name} not found")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("format_version") not in BUNDLE_FORMATS:
        raise StudyError(f"{label}: format_version {meta.get('format_version')!r}; TFOpt reads ptmcurve bundle formats "
                         f"{', '.join(map(str, BUNDLE_FORMATS))} (ptmcurve 0.4.0 to 0.5.x)")
    ds = meta.get("dataset") or {}
    declared = {"time_unit": ds.get("time_unit"), "value_type": ds.get("value_type")}
    ref = _reference_time(folder, meta, label)
    obs = pd.read_csv(folder / "observations.csv", keep_default_na=False,
                      dtype={"site_id": str, "condition": str, "replicate": str, "tech_replicate": str})
    need = {"site_id", "condition", "replicate", "time", "value", "used"}
    if need - set(obs.columns):
        raise StudyError(f"{label}: observations.csv lacks {sorted(need - set(obs.columns))}")
    n_all = len(obs)
    used = obs["used"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    obs = obs.loc[used].reset_index(drop=True)
    id_of, missing, ids_from = _bundle_ids(folder, obs, meta, site, label)
    obs["id"] = obs["site_id"].map(id_of)
    kinds = {}
    for cid in obs["id"].dropna().unique():
        try:
            accession, psite, ptm = parse_id(cid)
        except ValueError:
            raise StudyError(f"{label}: the id {cid!r} (from {ids_from}) is not a canonical id; TFOpt joins only on "
                             "PROTEIN-RESIDUE-POSITION-PTM") from None
        kinds[cid] = (bool(psite), ptm or "")
    other = sorted(c for c, (is_site, _) in kinds.items() if is_site != site)
    if other:
        raise StudyError(f"{label}: {len(other)} {'protein ids' if site else 'site ids'} in a bundle of a "
                         f"{'site' if site else 'protein'} layer (e.g. {other[0]!r}); a bundle holds one kind")
    obs["ptm"] = obs["id"].map(lambda c: kinds[c][1] if isinstance(c, str) else "")
    for column, want in spec["where"].items():
        name = str(column).strip().lower().replace(" ", "_")
        if name not in obs.columns:
            raise StudyError(f"{label}: where names the column {column!r}, which the bundle does not have")
        text = _ptm if name == "ptm" else _clean
        wanted = {text(w) for w in (want if isinstance(want, (list, tuple)) else [want])}
        obs = obs[obs[name].map(text).isin(wanted)]
    tech = obs["tech_replicate"].map(_clean) if "tech_replicate" in obs.columns else pd.Series("", index=obs.index)
    obs = obs.assign(replicate=[f"{r}.{t}" if t else r for r, t in zip(obs["replicate"].map(_clean), tech)],
                     condition=obs["condition"].map(_clean).replace("", "default"),
                     time=pd.to_numeric(obs["time"], errors="coerce"), value=pd.to_numeric(obs["value"], errors="coerce"))
    obs = obs.dropna(subset=["time", "value"])
    grid = sorted(obs["time"].unique())
    times = [_header(t) for t in grid]
    records, frames = [], []
    for (sid, cond, rep), g in obs.groupby(["site_id", "condition", "replicate"], sort=False):
        if g["time"].duplicated().any():
            raise StudyError(f"{label}: site_id {sid!r} has two values at one time in condition {cond!r}, replicate "
                             f"{rep!r}")
        rec = {"ptm_id": id_of[sid] or "", "condition": cond, "replicate": rep, "site_id": sid}
        if id_of[sid] is None:
            rec["missing"] = missing[sid]
        records.append(rec)
        frames.append(g.set_index("time")["value"].reindex(grid).to_numpy(dtype=float))
    frame = pd.DataFrame(np.array(frames).reshape(len(frames), len(grid)), columns=times)
    if isinstance(ref, dict):  # contrasts.csv is keyed by site_id; the rows by canonical id
        ref = {(id_of.get(sid), cond): t for (sid, cond), t in ref.items() if id_of.get(sid) is not None}
    spec["declared"] = {**declared, **({"baseline": ref} if ref is not None else {})}
    spec["record"] = {"bundle": spec["bundle"], "package_version": meta.get("version"),
                      "format_version": meta.get("format_version"), "rows": int(n_all), "rows_used": int(used.sum()),
                      "rows_layer": int(len(obs)), "tech_replicates": bool(any(tech)), "curves_read": False,
                      "ids_from": ids_from, "site_ids_without_id": sorted(missing),
                      "files": [n for n in _BUNDLE_FILES if (folder / n).is_file()]}
    spec["rows"] = (records, list(range(2, len(records) + 2)), times, frame, label)
    return spec["rows"]


def entities(path) -> pd.DataFrame:
    """The entities of a study's rows without a ``ptm_id``: the input of ``ptmweave map`` (ids_input.csv)."""
    return _entities(_layout(study_root(path)))


def _entities(layout) -> pd.DataFrame:
    keys = set()
    for layer in layout["layers"]:
        if "bundle" in layout["layers"][layer]:
            continue  # a bundle names its ids itself
        keys |= {_key(r, LAYERS[layer]) for r in _rows(layout, layer)[0] if not _clean(r.get("ptm_id"))}
    return pd.DataFrame(sorted(keys), columns=IDS_COLUMNS)


def _id_table(layout):
    """``{entity: ptmweave's answer}`` from ids_input.csv and ids.csv, or None without them."""
    root = layout["root"]
    asked, answered = root / IDS_INPUT, root / IDS
    if not asked.is_file() and not answered.is_file():
        return None
    again = f"run phoskintime study map {root}"  # PhosKinTime's words (its study.mapping), as in KinOpt
    if not (asked.is_file() and answered.is_file()):
        raise StudyError(f"{root}: {IDS_INPUT} and {IDS} go together; {again}")
    given = pd.read_csv(asked, dtype=str, keep_default_na=False)
    if list(given.columns) != IDS_COLUMNS:
        raise StudyError(f"{asked}: columns {', '.join(given.columns)}; expected {', '.join(IDS_COLUMNS)}")
    keys = [tuple(r) for r in given.itertuples(index=False, name=None)]
    want = {tuple(r) for r in _entities(layout).itertuples(index=False, name=None)}
    if set(keys) != want:
        new, gone = sorted(want - set(keys)), sorted(set(keys) - want)
        raise StudyError(f"{asked} does not list the data's entities ({len(new)} new, {len(gone)} gone, e.g. "
                         f"{(new or gone)[0]}); {again}")
    table = pd.read_csv(answered, dtype=str, keep_default_na=False)
    if {"input_row", "id", "gene", "status", "reason"} - set(table.columns) or len(table) != len(keys):
        raise StudyError(f"{answered} is not the output of ptmweave map for {IDS_INPUT}; {again}")
    order = pd.to_numeric(table["input_row"], errors="coerce")
    table = table.assign(input_row=order).sort_values("input_row")
    if (table["input_row"] - table["input_row"].min()).tolist() != list(range(len(keys))):
        raise StudyError(f"{answered}: input_row does not number the rows of {IDS_INPUT}")
    unknown = sorted(set(table["status"]) - set(STATUSES))
    if unknown:
        raise StudyError(f"{answered}: unknown status {unknown[0]!r}; known: {', '.join(STATUSES)}")
    return dict(zip(keys, table.to_dict("records")))


def _resolve(rec: dict, site: bool, table, label: str) -> dict:
    """The canonical id of a row: its ptm_id, else ptmweave's answer, else its readable accession; or why it has none."""
    protein, gene = _clean(rec.get("protein")), _clean(rec.get("gene"))

    def refuse(status, reason):
        return {"id": None, "status": status, "reason": reason, "gene": gene or None}

    if "missing" in rec:  # a bundle row without an id
        return refuse(*rec["missing"])

    readable = None
    if is_accession(protein):
        readable = protein
        if site:
            cells = _clean(rec.get("residue")).upper(), _position(rec.get("position")), _ptm(rec.get("ptm"))
            readable = f"{protein}-{'-'.join(cells)}" if all(cells) else None
    given, mapped = _clean(rec.get("ptm_id")), False
    if given:
        if readable is not None and readable != given:
            raise StudyError(f"{label}: ptm_id {given!r} and the readable columns ({readable!r}) disagree")
        found = given
    elif table is not None:
        hit = table[_key(rec, site)]
        gene = gene or hit["gene"].strip()
        if hit["status"] != "ok" or not hit["id"].strip():
            return refuse(hit["status"] if hit["status"] != "ok" else "unknown", hit["reason"] or hit["status"])
        found, mapped = hit["id"].strip(), True
        if site and is_numbered_isoform(protein):   # ptmweave < 0.3.0 answered ok
            return refuse("isoform", "a site on a numbered isoform has no id")
    elif is_numbered_isoform(protein):
        return refuse("isoform", "a numbered isoform is not a canonical id")
    elif not is_accession(protein):
        return refuse("unknown", f"not a UniProt accession, and the study has no {IDS}")
    elif readable is None:
        raise StudyError(f"{label}: a site needs residue, position and ptm (or ptm_id)")
    else:
        found = readable
    try:
        accession, psite, ptm = parse_id(found)
    except ValueError as exc:
        return refuse("isoform" if is_numbered_isoform(found) else "unknown", str(exc))
    if bool(psite) != site:
        if site and ptm in (None, "phospho"):
            raise StudyError(f"{label}: {found} is a protein id in a site sheet")
        if not site:
            raise StudyError(f"{label}: {found} is a site id in a protein or mRNA sheet")
    if site and (ptm != "phospho" or psite[:2] not in ("S_", "T_", "Y_")):
        return refuse("unknown", f"{found} is not a phosphosite of S, T or Y; the model reads those")
    return {"id": found, "accession": accession, "psite": psite, "status": "ok", "reason": "", "gene": gene or None,
            "mapped": mapped}


def _read_layer(layout, layer: str, table, meta: dict):
    """A layer as linear fold changes per row: ``(rows, declaration, times)``."""
    records, numbers, times, frame, label = _rows(layout, layer)
    spec = layout["layers"][layer]
    if "bundle" in spec:
        name = spec["bundle"]
        decl = _declaration(label, **{"metadata.json": spec["declared"], f"[study.sources.{name}]":
                                      layout["declared"].get(name)})
    else:
        sheet = spec["sheet"]
        decl = _declaration(label, **{"meta sheet": meta.get(sheet),
                                      f"[study.sources.{sheet}]": layout["declared"].get(sheet)})
    try:
        values = frame[times].apply(pd.to_numeric).to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{label}: a value is not a number ({exc})") from None
    axis = [parse_time_header(c) for c in times]
    kind, base = decl["value_type"], decl["baseline"]
    if kind.startswith("log2"):
        values = np.exp2(values)
    at = None
    if kind.endswith("intensity") and not isinstance(base, (str, dict)):
        at = [k for k, t in enumerate(axis) if np.isclose(t, base, rtol=1e-9, atol=1e-12)]
        if not at:
            raise StudyError(f"{label}: the baseline {base:g} is not one of its times {axis}")
    rows = []
    for n, rec, v in zip(numbers, records, values):
        key = _key(rec, LAYERS[layer])
        name = " ".join(x for x in (key[0] or key[1] or _clean(rec.get("ptm_id")) or _clean(rec.get("site_id")),
                                    key[2] + key[3]) if x)
        row = {**_resolve(rec, LAYERS[layer], table, f"{label} row {n}"), "label": name, "entity": key, "values": v,
               "condition": _clean(rec.get("condition")) or "default", "replicate": _clean(rec.get("replicate")),
               "state": _clean(rec.get("state")), "reference": True}
        finite = np.flatnonzero(np.isfinite(v))
        if kind.endswith("intensity") and len(finite):
            if isinstance(base, dict):
                t = base.get((row["id"], row["condition"]))
                hit = [k for k, x in enumerate(axis) if t is not None and np.isclose(x, t, rtol=1e-9, atol=1e-12)]
                ref = v[hit[0]] if hit else np.nan
            else:
                ref = v[finite[0]] if base == "first" else v[at[0]]
            row["reference"] = bool(np.isfinite(ref) and ref != 0)
            row["values"] = v / ref if row["reference"] else v
        rows.append(row)
    return rows, decl, axis


def _combine(rows, label: str):
    """One series per id, the mean of its replicates: ``(series by id, left out, which times are measured)``."""
    reps = {bool(r["replicate"]) for r in rows}
    if len(reps) > 1:
        raise StudyError(f"{label}: some rows have a replicate and some do not")
    left, groups, reached = [], {}, {}
    for r in rows:
        if r["id"] is None:
            left.append((r["label"], r["status"], r["reason"]))
        elif r["state"]:
            left.append((r["label"], INCOMPLETE, f"a State series ({r['state']}), not the abundance of the entity"))
        elif not r["reference"]:
            left.append((f"{r['label']} {r['replicate']}".strip(), NO_REFERENCE, "no finite, non-zero value at the baseline"))
        elif np.isfinite(r["values"]).any():
            groups.setdefault(r["id"], []).append(r)
        else:
            left.append((r["label"], INCOMPLETE, "no value"))
    measured = np.zeros(len(rows[0]["values"]), dtype=bool) if rows else np.zeros(0, dtype=bool)
    for i, group in groups.items():
        names = {r["entity"] for r in group if r.get("mapped")}
        if len(names) > 1:
            raise StudyError(f"{label}: {len(names)} entities reach one id, {i} "
                             f"({', '.join(sorted(r['label'] for r in group))}); keep one of them")
        block = np.array([r["values"] for r in group])
        by_rep = pd.Series([r["replicate"] for r in group])
        for rep in by_rep[by_rep.duplicated()].unique():
            if (np.isfinite(block[(by_rep == rep).to_numpy()]).sum(axis=0) > 1).any():
                raise StudyError(f"{label}: rows of {group[0]['label']} share a condition, a replicate and a time; give a "
                                 "replicate column")
        count = np.isfinite(block).sum(axis=0)
        reached[i] = {**group[0], "values": np.where(count > 0, np.nansum(block, axis=0) / np.maximum(count, 1), np.nan)}
        measured |= count > 0
    return reached, left, measured


def _network(layout) -> dict:
    folder, st = layout["network"], layout["study"]
    ref_path = folder / REFERENCE
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else None
    if not any((folder / f"edges.{ext}").is_file() for ext in ("parquet", "csv")) and ref is not None:
        build = st.get("network_build") or ref.get("build") or "(no build command is given)"
        raise StudyError(f"{folder}: the network is stored by reference and its tables are not in the folder. Build it in "
                         f"{layout['root']} with: {build}")
    net = read_network(folder)
    if ref is not None:
        differ = [n for n, p in net["files"].items() if (ref.get("files_sha256") or {}).get(n, "") != sha256(p)]
        if differ:
            raise StudyError(f"{folder}: {', '.join(sorted(differ))} differ from {REFERENCE}; this is not the study's network")
    return net


def prepare_study(path, condition=None, fill_gaps=False) -> Prepared:
    """Read a study folder and convert it to the model's form (see the module text).

    Args:
        path (str | Path): The study folder (or its config.toml).
        condition (str | None): The condition to fit; required when the data have several.
        fill_gaps (bool): As in ``prepare_inputs``: protein and phospho only, never the mRNA.

    Returns:
        Prepared: As ``prepare_inputs`` gives it, with the study's record in ``study`` and its files in ``sources``.

    Raises:
        StudyError: Anything missing, undeclared or ambiguous; the message names the file and the sheet.
    """
    layout = _layout(study_root(path))
    table, meta = _id_table(layout), _meta(layout)
    read = {layer: _read_layer(layout, layer, table, meta) for layer in layout["layers"]}
    found = sorted({r["condition"] for rows, *_ in read.values() for r in rows})
    if condition is None and len(found) > 1:
        raise StudyError(f"the study has the conditions {', '.join(found)}; TFOpt fits one: give it with --condition "
                         "(condition in [tfopt] or RunConfig)")
    condition = str(condition) if condition is not None else (found[0] if found else "default")
    parts, left, record, declared = {}, [], {}, {}
    for layer, (rows, decl, axis) in read.items():
        spec = layout["layers"][layer]
        sheet = spec.get("sheet")
        label = f"ptmcurve bundle {spec['bundle']}" if sheet is None else f"{layout['data'].name} sheet {sheet!r}"
        chosen = [r for r in rows if r["condition"] == condition]
        if not chosen:
            raise StudyError(f"{label} has no row of the condition {condition!r} (conditions of the study: "
                             f"{', '.join(found)})")
        series, out, measured = _combine(chosen, label)
        minutes = [to_minutes(t, decl["time_unit"]) for t in axis]
        parts[layer] = (series, minutes, measured)
        left += [(TABLE_OF[layer], *x) for x in dict.fromkeys(out)]
        source = {"sheet": sheet} if sheet is not None else {"bundle": spec["bundle"], "ptmcurve": spec["record"]}
        shown = {f"{k[0]}|{k[1]}": t for k, t in decl["baseline"].items()} if isinstance(decl["baseline"], dict) \
            else decl["baseline"]
        declared[layer] = {**decl, "baseline": shown}
        record[layer] = {**source, **decl, "baseline": shown, "times": axis, "series": 0,
                         "replicates": sorted({r["replicate"] for r in chosen if r["replicate"]})}
    ms = [k for k in ("protein", "phospho") if k in parts]
    grids = {k: [t for t, m in zip(parts[k][1], parts[k][2]) if m] for k in parts}
    if len(ms) == 2 and grids["protein"] and grids["phospho"] and not (
            len(grids["protein"]) == len(grids["phospho"])
            and np.allclose(grids["protein"], grids["phospho"], rtol=1e-9, atol=1e-12)):
        raise StudyError(f"protein is measured at {grids['protein']} min and phospho at {grids['phospho']} min; TFOpt needs "
                         "both at the same times")
    tables, ents, gaps = {}, [], []
    for name, layers in (("input1", ms), ("input3", ["mrna"])):
        grid = next((grids[k] for k in layers if grids[k]), [])
        rows = []
        for layer in layers:
            series, _, measured = parts[layer]
            for i, r in series.items():
                v = r["values"][measured]
                if not np.isfinite(v).all():
                    missing = [t for t, x in zip(grid, v) if not np.isfinite(x)]
                    filled = fill_series(v, grid) if fill_gaps and name == "input1" else None
                    gaps.append({"input": name, "label": r["label"], "accession": r["accession"],
                                 "psite": r["psite"] or "", "times_min": missing, "filled": filled is not None})
                    if filled is None:
                        left.append((name, r["label"], INCOMPLETE,
                                     f"no value at {', '.join(map(format_time, missing))} min"))
                        continue
                    v = filled
                record[layer]["series"] += 1
                ents.append((name, r["label"], i, r["gene"] or None))
                rows.append({"GeneID": r["accession"], **({"Psite": r["psite"]} if name == "input1" else {}),
                             **dict(zip(map(format_time, grid), v))})
        if not rows:
            first = next((x for x in left if x[0] == name), None)
            raise StudyError(f"{layout['data'].name}: no usable series in {' and '.join(layers)}"
                             + (f" (first: {first[1]}, {first[3]})" if first else "")
                             + f". If the rows hold gene names, run phoskintime study map {layout['root']}")
        tables[name] = (pd.DataFrame(rows), grid)
    decl = {}
    for name, layers in (("input1", ms), ("input3", ["mrna"])):
        d = [declared[k] for k in layers]
        same = all(x == d[0] for x in d)
        decl[name] = d[0] if same else {"time_unit": "min", "value_type": "mixed", "baseline": None}
    files = {k: layout[k] for k in ("data", "config", "mechanism") if layout[k] is not None}
    if (layout["root"] / SETTINGS).is_file():
        files["settings"] = layout["root"] / SETTINGS
    if table is not None:
        files.update(ids=layout["root"] / IDS, ids_input=layout["root"] / IDS_INPUT)
    for layer, spec in layout["layers"].items():
        for name in spec.get("record", {}).get("files", []):
            files[f"bundle {layer} {name}"] = spec["path"] / name
    study = {"name": layout["name"], "condition": condition, "conditions": found, "layers": record,
             "network_storage": str(layout["study"].get("network_storage", "copy")),
             "files_sha256": {p.relative_to(layout["root"]).as_posix(): sha256(p) for p in files.values()}}
    return assemble(tables["input1"], tables["input3"], _network(layout), decl, ents, left, study=study,
                    sources={k: files[k] for k in ("data", "ids") if k in files}, network_folder=layout["network"], gaps=gaps)
