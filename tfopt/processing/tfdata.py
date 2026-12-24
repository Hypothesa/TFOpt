"""What a fit does with TFs that have no data, and what that means for the weights (issue #26; KinOpt #22).

A TF has data when it has a base series: its input1 protein row, its input3 mRNA, or its own phosphosites
(``tfseries.build_tf_series``). A TF without any is handled by ``tf_data_fallback`` (KinOpt's
``kinase_data_fallback``, with targets in place of sites):

- ``drop`` (default; the behaviour of 0.3): only that TF's edges are dropped. A target keeps its other TFs, and their
  α are **conditional**: they still sum to 1 over the TFs that are left, so they can hold the share of the dropped
  ones. A target that loses every TF is not fitted.
- ``error``: the run stops, naming the TFs and their targets.
- ``drop_targets``: every target that loses a TF is left out of the fit, so no fitted α is conditional.

The record (``tf_data`` of run_config.json and of the bundle manifest) names every TF without data, the dropped edges,
the conditional targets and the targets not fitted. It also lists the **own-gene edges**: a TF that regulates its own
gene. When that TF's base series is its own mRNA, the target's series is one of its own regulators' series, and α = 1
on it explains the target exactly whatever the other TFs do.

β that the data do not determine are labelled (``beta_status``): a TF with one series (its protein, its mRNA, or a
single phosphosite) has β = 1 by its constraint, not from the data: ``fixed_single_series``; the others ``fitted``.
"""
from __future__ import annotations

#: The settings of ``tf_data_fallback``.
TF_DATA_FALLBACKS = ("drop", "error", "drop_targets")
#: What conditional α mean (KinOpt's text, with targets and TFs).
CONDITIONAL_WEIGHTS = (
    "the alpha of a target that lost a TF without data are conditional on the drop: they still sum to 1 over the "
    "remaining TFs, so they can contain the share of the dropped ones. Do not compare them with weights fitted to all "
    "TFs")
HAS_DATA = "the TF's input1 protein row, its input3 mRNA or any of its own input1 phosphosites has a series"
#: Values of ``beta_status``.
BETA_STATUSES = ("fitted", "fixed_single_series")


def check_fallback(value) -> str:
    """Return ``value`` if it is a ``tf_data_fallback`` setting; raise ValueError otherwise."""
    if value not in TF_DATA_FALLBACKS:
        raise ValueError(f"tf_data_fallback {value!r} is not supported; choose from {', '.join(TF_DATA_FALLBACKS)}")
    return value


def tf_data_record(reg_map, sources, excluded, targets, fallback="drop", genes=None) -> dict:
    """The record of the TFs without data and of what the fallback does with their edges.

    Args:
        reg_map (dict): Target -> its TFs in the network (before any TF is dropped).
        sources (dict): TF -> source of its base series, for the TFs that have data (``TFSeries.sources``).
        excluded (dict): TF -> why it has no series (``TFSeries.excluded``).
        targets (iterable): The targets with an mRNA series (the others are not modelled at all).
        fallback (str): ``tf_data_fallback``.
        genes (dict | None): Accession -> gene symbol, for display.

    Returns:
        dict: ``fallback``, ``has_data``, ``tfs_with_data``, ``tfs_without_data``, ``dropped_edges``,
        ``conditional_targets``, ``targets_without_tf``, ``targets_dropped``, ``conditional_weights`` and
        ``own_gene_edges``. With ``error`` the lists are those the run would have dropped.
    """
    check_fallback(fallback)
    genes = genes or {}
    modelled = set(targets)
    edges = {g: list(dict.fromkeys(tfs)) for g, tfs in reg_map.items() if g in modelled and tfs}
    used_tfs = sorted({tf for tfs in edges.values() for tf in tfs})
    missing = [tf for tf in used_tfs if tf not in sources]
    conditional, without, dropped_targets = [], [], []
    for g in sorted(edges):
        lost = [tf for tf in edges[g] if tf not in sources]
        left = [tf for tf in edges[g] if tf in sources]
        if not lost:
            continue
        if not left:
            without.append(g)
        elif fallback == "drop_targets":
            dropped_targets.append(g)
        else:
            conditional.append({"target_id": g, "lost_tfs": lost, "remaining_tfs": left})
    gone = set(dropped_targets)
    dropped = [{"source_id": tf, "target_id": g} for g in sorted(edges) for tf in edges[g]
               if tf not in sources or g in gone]
    own = [{"source_id": tf, "target_id": g, "series": sources[tf] if sources[tf] in ("protein", "mrna", "first_site")
            else "phosphosites"}
           for g in sorted(edges) if g not in gone for tf in edges[g] if tf == g and tf in sources]
    return {
        "fallback": fallback, "has_data": HAS_DATA,
        "tfs_with_data": [{"tf": tf, "gene": genes.get(tf), "series": _kind(sources[tf])} for tf in used_tfs
                          if tf in sources],
        "tfs_without_data": [{"tf": tf, "gene": genes.get(tf), "reason": excluded.get(tf, "no series"),
                              "lost_targets": sorted(g for g, tfs in edges.items() if tf in tfs)} for tf in missing],
        "dropped_edges": dropped,
        "conditional_targets": conditional,
        "targets_without_tf": without,
        "targets_dropped": dropped_targets,
        "conditional_weights": CONDITIONAL_WEIGHTS,
        "own_gene_edges": own,
    }


def _kind(source) -> str:
    return source if source in ("protein", "mrna", "first_site") else "phosphosites"


def error_message(record) -> str:
    """The message of ``tf_data_fallback = "error"`` for a record with TFs without data ('' if there are none)."""
    if not record["tfs_without_data"]:
        return ""
    names = "; ".join(f"{t['tf']} ({t['reason']}; targets {', '.join(t['lost_targets'])})"
                      for t in record["tfs_without_data"][:10])
    return (f"{len(record['tfs_without_data'])} TF(s) without data: {names}. Add their series, or set "
            "tf_data_fallback to drop or drop_targets")


def beta_status(n_series: int) -> str:
    """``fitted`` for a TF with two or more series, ``fixed_single_series`` for one (β = 1 by its constraint)."""
    return "fitted" if n_series >= 2 else "fixed_single_series"


def own_gene_note(edge) -> str:
    """Why an own-gene edge is listed, in words."""
    if edge["series"] == "mrna":
        return (f"TF {edge['source_id']} regulates its own gene, and its series is that gene's mRNA: alpha = 1 on it "
                "explains the target exactly")
    return f"TF {edge['source_id']} regulates its own gene (its series: {edge['series']})"
