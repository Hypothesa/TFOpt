# tfopt-vis: reading bundle schema 1.1 (proposal)

This is a proposal for [tfopt-vis](https://github.com/bibymaths/tfopt-vis). Nothing in that repository has been changed.
tfopt-vis 0.1.0 vendors contract 1.0. It opens a 1.1 bundle against that contract, with the notice "newer than this viewer
knows (1.0)". TFOpt's tests check that a 1.1 manifest passes the 1.0 schema this way, and that every 1.0 table keeps its
columns and types.

**Without any change in the viewer**, a 1.1 bundle opens, but its axes and labels show UniProt accessions instead of gene
symbols, because `mrna` and `tf` now hold canonical ids.

**Proposal:** copy `contracts/tfopt/1.1/` unchanged, set `maxKnownMinor` to 1 and choose the schema by the bundle's own
version (a 1.0 bundle must still be checked against 1.0), then add the following.

| Where | Meaning | What the viewer shows |
|---|---|---|
| table `entities` (`table`, `input`, `id`, `gene`) | The canonical id and gene symbol of every row of the data files | Label every axis, node and table row with `gene`; show the id in the tooltip. Join and group by id only: two ids may share a symbol. Without a symbol, show the id. |
| `edge_weights`: `target_id`, `source_id`, `target_gene`, `tf_gene`, `network_sign` | Ids and symbols of the edge; the sign recorded in the network (0: none recorded) | An optional column **"Sign in network"**. Never merge it with the fitted sign, which comes from β. |
| `regulator_weights`: `source_id`, `tf_gene`, `site_id`; `site_id` in other tables | Canonical id of the component | Site labels as gene and site, with `site_id` in the tooltip |
| manifest `network_provenance` | Hashes, sources, licences and storage of the network | Overview: **"Network"** with `input_sha256`, `edges_sha256`, sources and `score_kind`. State "scores not used as weights". |
| `network_provenance.licences` | `non_commercial`, `no_redistribution`, licence names | A badge for each restriction, repeated in exports |
| `network_provenance.storage` = `reference`, warning `network_by_reference` | The network's files and `input4` are not in the bundle | Show them as **referenced**, not missing. The excluded-edges panel (`readInput4`) needs `input4.csv`: say why it is empty. |
| manifest `identifiers.unresolved` | Entities left out, with status and reason | Inputs section: a table **"Not mapped"** |
| manifest `time`, `values` | Declared units, value types and baselines | Overview: input unit and value type per file. The tables stay in minutes and linear fold changes. |
| manifest `source_inputs` | sha256 of the files the user gave | List beside `inputs`, as "as given" and "as read" |
| manifest `study` (only for a run of a study folder) | Name, condition fitted, and per layer the sheet, unit, value type and replicates | Overview: study name and condition. When protein and phospho sheets differ, `values.input1.value_type` is `mixed`: show the layers of `study` instead. |
| manifest `weight_signs` | What the sign of α and β means | Help text of the weight panels, shown as written |
| `provenance/General/` | The start files in the form phoskintime reads | List under Files. The starts panels keep using `arrays/multistart_params.npy`. |

A comparison of two bundles should warn when their `edges_sha256` differ. `input_sha256` is the hash of the entity list a
network was built from, so equal values do not mean equal networks.

**When its fixtures move to a newer TFOpt:** `tests/fixtures/make_fixtures.py` pins `tfopt==0.2.0`, so nothing breaks now. Its
`RELATIVE` names `input4`, which TFOpt no longer reads. Replace that entry with `"network": "data/network"`.

**Tests to add there:** a 1.1 bundle and a by-reference bundle made with `tfopt example` (invented data), and an
unchanged 1.0 bundle.
