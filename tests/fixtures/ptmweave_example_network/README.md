# Example network (ptmweave-network/1)

A small, **invented** network in format v1: the accessions, genes, sites, scores and references are not real. Other
repositories may copy this folder into their tests. It changes only when the format changes.

It holds proteins and phospho sites; `enzyme->site` edges with sign +1 and -1, one of them predicted; a `tf->gene`
edge; `protein-protein` edges; a `ptm<->ptm` edge; an unmapped input entity; and a non-commercial licence entry
(`licences.non_commercial` is true). `entities.csv` is the input its manifest records.

Regenerate with `uv run python tools/make_example_network.py`.
