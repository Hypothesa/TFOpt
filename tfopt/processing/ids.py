"""Canonical identifiers of the ecosystem (ptmweave's; PhosKinTime CONTRACTS.md section 1).

A protein (and the gene that encodes it) is its UniProt accession (``P04637``); a site is
``PROTEIN-RESIDUE-POSITION-PTM`` (``P04637-S-15-phospho``). Data and network are joined on these ids only; gene symbols
are kept for display. Symbols become ids with ``ptmweave map --key`` (TFOpt reads its output table and never imports
ptmweave). An entity without an id is listed with its status and reason, and left out; nothing is guessed.
"""
from __future__ import annotations

import re

import pandas as pd

#: ptmweave's statuses (idmap.STATUSES). A new status is a contract change, so any other value is refused.
STATUSES = ("ok", "unknown", "isoform", "ambiguous_gene", "residue_mismatch")
#: Columns of `ptmweave map`'s output; with --key the key column comes first, under its own name.
MAP_COLUMNS = ("input_row", "input", "id", "accession", "gene", "residue", "position", "ptm", "status", "reason")
#: The key column `tfopt ids-input` writes.
KEY = "key"
UNRESOLVED_COLUMNS = ["table", "input", "status", "reason"]
#: UniProt's accession format (https://www.uniprot.org/help/accession_numbers).
_ACCESSION = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
_ISOFORM = re.compile(r"^(?P<acc>\S+?)-\d+(?:[\s-].*)?$")
_SITE = re.compile(r"^(?P<protein>[^-\s]+)-(?P<residue>[A-Z])-(?P<position>[1-9][0-9]*)-(?P<ptm>[a-z]+)$")
#: TFOpt's site label: a phosphosite S_/T_/Y_<position>.
_PSITE = re.compile(r"^(?P<residue>[STY])_(?P<position>[1-9][0-9]*)$")


def is_accession(text) -> bool:
    """True if ``text`` has the format of a UniProt accession."""
    return bool(_ACCESSION.match(str(text).strip()))


def is_numbered_isoform(text) -> bool:
    """True for ``ACC-n`` (``P04637-1`` included), alone or followed by a site: `-1` need not be the canonical sequence."""
    m = _ISOFORM.match(str(text).strip())
    return bool(m and is_accession(m["acc"]))


def parse_id(node_id) -> tuple:
    """``(accession, psite, ptm)`` of a canonical id; psite is ``""`` and ptm None for a protein.

    Raises:
        ValueError: Not a canonical id.
    """
    text = str(node_id).strip()
    if is_accession(text):
        return text, "", None
    m = _SITE.match(text)
    if m and is_accession(m["protein"]):
        return m["protein"], f"{m['residue']}_{m['position']}", m["ptm"]
    raise ValueError(f"{node_id!r} is not a canonical id (P04637 or P04637-S-15-phospho)")


def site_id(accession, psite) -> str:
    """The canonical id of a TFOpt row: the accession, or ``ACC-S-15-phospho`` for psite ``S_15``."""
    psite = "" if psite is None or pd.isna(psite) else str(psite).strip()
    if not psite:
        return str(accession)
    m = _PSITE.match(psite)
    if not m:
        raise ValueError(f"{accession} {psite!r}: not a phosphosite S_/T_/Y_<position>")
    return f"{accession}-{m['residue']}-{m['position']}-phospho"


def entity_key(gene, psite="") -> str:
    """The key of an input row in the id table: ``TFA`` for a protein or mRNA, ``TFA|S_10`` for a site."""
    return f"{str(gene).strip()}|{psite}" if psite else str(gene).strip()


def ids_input(*tables) -> pd.DataFrame:
    """The entity table for ``ptmweave map --key key``: one row per entity of the given input tables.

    Args:
        *tables (DataFrame): input1 (``GeneID``, ``Psite``), input3 (``GeneID``), a legacy input4 (``Source``,
            ``Target``).

    Returns:
        DataFrame: ``key, protein, residue, position, ptm``. Rows whose Psite is not S_/T_/Y_ are not listed.
    """
    rows = {}
    for t in tables:
        if t is None:
            continue
        if "GeneID" in t:
            pairs = zip(t["GeneID"], t["Psite"].fillna("") if "Psite" in t else [""] * len(t))
        else:
            pairs = ((g, "") for column in ("Source", "Target") for g in t[column])
        for gene, psite in pairs:
            gene, psite = str(gene).strip(), str(psite).strip()
            m = _PSITE.match(psite)
            if psite and not m:
                continue
            rows.setdefault(entity_key(gene, psite), (gene, m["residue"] if m else "", m["position"] if m else "",
                                                      "phospho" if m else ""))
    return pd.DataFrame([(k, *v) for k, v in rows.items()], columns=[KEY, "protein", "residue", "position", "ptm"])


def read_ids(path) -> dict:
    """The output of ``ptmweave map --key``: ``{key: {id, gene, status, reason}}``.

    Raises:
        ValueError: No key column, missing columns, an unknown status, a repeated key with different answers, or an
            ``ok`` row without a canonical id.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in MAP_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: not the output of `ptmweave map` (missing columns {', '.join(missing)})")
    keys = [c for c in table.columns if c not in MAP_COLUMNS]
    if len(keys) != 1:
        raise ValueError(f"{path}: one key column is needed; write the table with `ptmweave map ids_input.csv --key "
                         f"{KEY} -o ids.csv`")
    out = {}
    for n, r in enumerate(table.to_dict("records"), 2):
        if r["status"] not in STATUSES:
            raise ValueError(f"{path} line {n}: unknown status {r['status']!r}; known: {', '.join(STATUSES)}")
        key = r[keys[0]].strip()
        rec = {"id": None, "gene": r["gene"].strip() or None, "status": r["status"], "reason": r["reason"].strip()}
        if r["status"] == "ok":
            try:
                parse_id(r["id"])
            except ValueError as exc:
                raise ValueError(f"{path} line {n}: status ok, but {exc}") from None
            rec["id"] = r["id"].strip()
            if "-" in rec["id"] and is_numbered_isoform(r["input"]):   # ptmweave < 0.3.0 answered ok for ACC-1 sites
                rec = {**rec, "id": None, "status": "isoform", "reason": "a site on a numbered isoform has no id"}
        if key in out and out[key] != rec:
            raise ValueError(f"{path} line {n}: key {key!r} is listed twice with different answers")
        out[key] = rec
    return out


def resolve(gene, psite="", *, table=None, ptm_id=None) -> dict:
    """The canonical id of one input row, or why it has none.

    Args:
        gene: The row's ``GeneID``: a UniProt accession, or a name listed in ``table``.
        psite: ``""`` (protein or mRNA) or ``S_15``.
        table (dict | None): ``read_ids``'s result. With a table every entity is looked up in it.
        ptm_id: The row's own canonical id, if the input carries one. It wins; a disagreement with an accession in
            ``gene`` or with ``psite`` is an error.

    Returns:
        dict: ``id``, ``accession``, ``psite``, ``gene``, ``status``, ``reason`` (id None unless status is ``ok``).
    """
    gene, psite = str(gene).strip(), str(psite).strip()

    def refuse(status, reason, symbol=None):
        return {"id": None, "accession": None, "psite": psite, "gene": symbol, "status": status, "reason": reason}

    if psite and not _PSITE.match(psite):
        return refuse("unknown", "Psite is neither empty nor a phosphosite S_/T_/Y_<position>")
    given = "" if ptm_id is None or pd.isna(ptm_id) else str(ptm_id).strip()
    symbol = None
    if given:
        if is_numbered_isoform(given):
            return refuse("isoform", "a site on a numbered isoform has no id")
        found = given
        if table is not None:
            symbol = (table.get(entity_key(gene, psite)) or {}).get("gene")
    elif table is not None:
        rec = table.get(entity_key(gene, psite))
        if rec is None:
            return refuse("unknown", "not in the id table")
        if rec["status"] != "ok":
            return refuse(rec["status"], rec["reason"] or rec["status"], rec["gene"])
        found, symbol = rec["id"], rec["gene"]
    elif is_accession(gene):
        found = site_id(gene, psite)
    elif is_numbered_isoform(gene):
        return refuse("isoform", "a numbered isoform is not a canonical id; map it with `ptmweave map --key`")
    else:
        return refuse("unknown", "not a UniProt accession, and no id table is given (`ptmweave map --key`)")
    accession, found_psite, ptm = parse_id(found)
    if ptm not in (None, "phospho"):
        return refuse("unknown", f"{found} is not a phosphosite; the model reads phosphosites", symbol)
    if found_psite != psite or (given and is_accession(gene) and accession != gene):
        raise ValueError(f"the id {found} disagrees with the row {gene} {psite}".rstrip())
    return {"id": found, "accession": accession, "psite": psite, "gene": symbol, "status": "ok", "reason": ""}
