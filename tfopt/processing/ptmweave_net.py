"""Read a ptmweave network (``ptmweave-network/1``: nodes, edges and manifest.json) and take its TF → gene edges.

TFOpt uses the ``tf->gene`` edges, whatever their sign: the fit does not read the sign, which is recorded with each
edge. Every other edge (kinase and phosphatase ``enzyme->site`` edges, ``ptm<->ptm``, ``protein-protein``) is counted by
reason and not used. A score is recorded with its source's ``score_kind`` from the manifest and is never a weight.
No dependency on ptmweave: the format is parquet (or csv) plus JSON.

``convert_input4`` is the legacy converter: it writes the former ``input4.csv`` (``Source``, ``Target``) as a network
folder, so a run has one kind of network input with one provenance record.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tfopt.processing.ids import parse_id, resolve

FORMAT = "ptmweave-network/1"
EDGE_COLUMNS = ["source_id", "target_id", "edge_type", "sign", "score", "evidence_class", "source_db", "db_version",
                "reference", "licence"]
NODE_COLUMNS = ["id", "kind", "uniprot", "gene", "residue", "position", "ptm", "in_input"]


class NetworkError(ValueError):
    """A folder that is not a ptmweave network of format 1, or an edge that breaks the format."""


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _table(folder: Path, name: str):
    for path in (folder / f"{name}.parquet", folder / f"{name}.csv"):
        if path.is_file():
            table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype=str,
                                                                                      keep_default_na=False)
            return table, path
    raise NetworkError(f"network {folder}: no {name}.parquet or {name}.csv")


def read_network(folder) -> dict:
    """``{nodes, edges, manifest, files}`` of a network folder; ``files`` maps each file read to its path.

    Raises:
        NetworkError: Another format, a missing file or column, no ``input.sha256``, or a source without a
            ``score_kind``.
    """
    folder = Path(folder)
    man = folder / "manifest.json"
    if not man.is_file():
        raise NetworkError(f"network {folder}: no manifest.json")
    manifest = json.loads(man.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise NetworkError(f"network {folder}: format {manifest.get('format')!r}; this TFOpt reads {FORMAT!r}")
    if not (manifest.get("input") or {}).get("sha256"):
        raise NetworkError(f"network {folder}: the manifest has no input.sha256")
    if not isinstance(manifest.get("licences"), dict):
        raise NetworkError(f"network {folder}: the manifest has no licence summary")
    nodes, n_path = _table(folder, "nodes")
    edges, e_path = _table(folder, "edges")
    for name, table, need in (("nodes", nodes, {"id", "gene"}),
                              ("edges", edges, {"source_id", "target_id", "edge_type", "sign", "source_db"})):
        if need - set(table.columns):
            raise NetworkError(f"network {folder}: {name} lack {sorted(need - set(table.columns))}")
    for name, table in (("nodes", nodes), ("edges", edges)):
        said = (manifest.get("counts") or {}).get(name)
        if said != len(table):
            raise NetworkError(f"network {folder}: {len(table)} {name}, the manifest says {said}; the table was changed "
                               "after the network was built")
    for db in sorted(set(map(str, edges["source_db"]))):
        if "score_kind" not in ((manifest.get("sources") or {}).get(db) or {}):
            raise NetworkError(f"network {folder}: the manifest gives no sources.{db}.score_kind; a score is read with "
                               "its kind, never from the score column alone")
    return {"nodes": nodes, "edges": edges, "manifest": manifest,
            "files": {"manifest.json": man, n_path.name: n_path, e_path.name: e_path}}


def _reason(edge_type: str, sign: int) -> str:
    """Why an edge is not used."""
    if edge_type == "enzyme->site":
        return "phosphatase" if sign < 0 else "kinase_site" if sign > 0 else "unsigned_enzyme"
    return edge_type if edge_type in ("ptm<->ptm", "protein-protein") else "other"


def tf_edges(net: dict):
    """The TF → gene edges of a network and their provenance record.

    Returns:
        tuple: ``(edges, genes, record)``: ``edges`` has ``Source, Target`` (accessions, first appearance first) and
        ``Sign`` (+1, -1; 0 unknown, or sources that disagree); ``genes`` maps accession to display symbol; ``record``
        is the bundle manifest's ``network_provenance`` without its storage fields.
    """
    manifest = net["manifest"]
    signs, left, by_source = {}, {}, {}
    for db in sorted(set(map(str, net["edges"]["source_db"]))):
        s = manifest["sources"][db]
        by_source[db] = {"score_kind": s["score_kind"], "score_range": s.get("score_range"),
                         "licence": s.get("licence"), "non_commercial": s.get("non_commercial"),
                         "edges_used": 0, "edges_left_out": 0}
    for r in net["edges"].itertuples(index=False):
        kind = str(r.edge_type)
        try:
            sign = int(float(r.sign))
            source, target = parse_id(r.source_id), parse_id(r.target_id)
        except (TypeError, ValueError) as exc:
            raise NetworkError(f"network edge {r.source_id} -> {r.target_id}: {exc}") from None
        if kind == "tf->gene" and not source[1] and not target[1]:
            signs.setdefault((source[0], target[0]), []).append(sign)
            by_source[str(r.source_db)]["edges_used"] += 1
        else:
            reason = _reason(kind, sign)
            left[reason] = left.get(reason, 0) + 1
            by_source[str(r.source_db)]["edges_left_out"] += 1
    known = {pair: {s for s in found if s} for pair, found in signs.items()}
    edges = pd.DataFrame([(a, b, next(iter(k)) if len(k) == 1 else 0) for (a, b), k in known.items()],
                         columns=["Source", "Target", "Sign"])
    nodes = net["nodes"]
    genes = {str(i): str(g) for i, g in zip(nodes["id"], nodes["gene"]) if "-" not in str(i) and pd.notna(g) and str(g)}
    files = {name: sha256(p) for name, p in net["files"].items()}
    edges_file = next(name for name in files if name.startswith("edges."))
    record = {"format": FORMAT, "ptmweave_version": manifest.get("ptmweave_version"),
              "input_sha256": manifest["input"]["sha256"],
              # The bytes of the edge table read (edges.parquet if present, else edges.csv). PhosKinTime compares them
              "edges_sha256": files[edges_file], "edges_file": edges_file,
              "files_sha256": files, "licences": manifest["licences"], "sources": by_source,
              "edges_used": int(len(edges)), "edges_left_out": left,
              "sign_conflicts": sum(len(k) > 1 for k in known.values()), "score_used_as_weight": False,
              "unmapped": manifest.get("unmapped") or []}
    return edges, genes, record


def convert_input4(input4, out_dir, *, ids=None, licence=None, redistributable=False) -> dict:
    """Write a legacy ``input4.csv`` (``Source`` TF, ``Target`` gene) as a ``ptmweave-network/1`` folder.

    A hand-made table says nothing about its origin, so without a ``licence`` its terms are recorded as unknown and
    the network as not redistributable (a run bundle then refers to it by sha256 only). Prefer ``ptmweave build``.

    Args:
        input4 (str | Path): The legacy table.
        out_dir (str | Path): The network folder to write; it must not exist.
        ids (str | Path | None): Output of ``ptmweave map --key`` for the names (not needed for accessions).
        licence (str | None): The licence of the edges, if you know it.
        redistributable (bool): The licence allows redistribution (needs ``licence``).

    Returns:
        dict: ``folder``, ``edges`` (number written) and ``unresolved`` (DataFrame: names without an id; their edges
        are left out).
    """
    from tfopt.processing.ids import read_ids
    from tfopt.processing.map import regulation_map
    if redistributable and not licence:
        raise ValueError("name the licence that allows redistribution (--licence)")
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new network folder")
    frame = pd.read_csv(input4, dtype=str)
    regulation_map(frame)  # its checks: Source and Target present and not empty
    table = None if ids is None else read_ids(ids)
    found, unresolved = {}, []
    for name in dict.fromkeys(str(x).strip() for row in frame[["Source", "Target"]].itertuples(index=False) for x in row):
        r = found[name] = resolve(name, table=table)
        if r["status"] != "ok":
            unresolved.append((name, r["status"], r["reason"]))
    unresolved = pd.DataFrame(unresolved, columns=["input", "status", "reason"])
    pairs = dict.fromkeys((found[a.strip()]["id"], found[b.strip()]["id"])
                          for a, b in frame[["Source", "Target"]].itertuples(index=False, name=None))
    pairs = [p for p in pairs if None not in p]
    if not pairs:
        raise ValueError(f"{input4}: no edge has canonical ids at both ends; map the names with `ptmweave map --key`")
    text = licence or "unknown"
    edges = pd.DataFrame([(a, b, "tf->gene", 0, None, "curated", "input4", None, None, text) for a, b in pairs],
                         columns=EDGE_COLUMNS).astype({"score": "float64"})
    symbol = {r["id"]: r["gene"] for r in found.values() if r["id"]}
    nodes = pd.DataFrame([(i, "protein", i, symbol[i], None, None, None, True)
                          for i in dict.fromkeys(x for p in pairs for x in p)], columns=NODE_COLUMNS)
    nodes["position"] = nodes["position"].astype("Int64")
    manifest = {
        "format": FORMAT, "ptmweave_version": "none (written by tfopt convert-input4)",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {"file": Path(input4).name, "sha256": sha256(input4), "rows": int(len(frame))},
        "sources": {"input4": {"title": "legacy TFOpt input4 table", "status": "on", "version": None, "licence": text,
                               "licence_url": "", "non_commercial": not redistributable,
                               "redistribution": "yes" if redistributable else "unknown",
                               "files": [], "citation": "", "score_kind": "none", "score_range": None}},
        "filters": {"sources": ["input4"]},
        "unmapped": [{"entity": r.input, "reason": r.reason} for r in unresolved.itertuples()],
        "licences": {"licences": [text], "non_commercial": not redistributable,
                     "no_redistribution": not redistributable,
                     "notes": ["Converted from a legacy input4 table. Its evidence is not recorded (evidence_class says "
                               "curated because format v1 needs a class)."
                               + ("" if redistributable else " Terms unknown: treated as non-commercial and not "
                                  "redistributable.")]},
        "counts": {"nodes": int(len(nodes)), "edges": int(len(edges))}}
    out.mkdir(parents=True)
    nodes.to_parquet(out / "nodes.parquet", index=False)
    edges.to_parquet(out / "edges.parquet", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return {"folder": out, "edges": len(edges), "unresolved": unresolved}
