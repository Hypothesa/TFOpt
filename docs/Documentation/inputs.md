# Inputs: ids, times, values and networks

A run reads two data files and one network. TFOpt assumes nothing about them: the time unit and the kind of value are
declared, entities carry canonical ids, and the edges come from a [ptmweave](https://github.com/bibymaths/ptmweave)
network. The conventions are those of PhosKinTime's `docs/ecosystem/CONTRACTS.md`.

| Input | Setting | Content |
|---|---|---|
| input1 | `input1` | TF protein and phosphosite series: `GeneID`, `Psite` (empty for the protein row, else `S_10`), then one column per time |
| input3 | `input3` | mRNA series: `GeneID`, then one column per time |
| network | `network` | A ptmweave network folder (`ptmweave-network/1`), Parquet or CSV |
| ids | `ids` | The output of `ptmweave map --key key`; only needed when `GeneID` holds names instead of accessions |

A `gene` column is allowed in both data files. It is for display only.

## Times

Time columns are named by their time: `0`, `0.5`, `4`, `960`. Declare the unit with `time_unit` (`s`, `min` or `h`), one
for both files or one per file:

```toml
time_unit = {input1 = "min", input3 = "h"}
```

- Positional columns `x1 … xN` are refused. The error names `phoskintime convert-times`, which renames them.
- Times must be strictly increasing. TFOpt has no built-in time grid.
- Everything after reading is in minutes: the model's tables, the workbook headers and the bundle.
- `time_points` and `ms_time_points` are optional checks (minutes). If set, they must equal the times of input3 and input1.

## Values

Declare `value_type`, one for both files or one per file. The model fits linear fold changes, so each kind is converted:

| `value_type` | Conversion | `baseline` |
|---|---|---|
| `linear_fc` | none | not used |
| `log2_fc` | 2^v | not used |
| `intensity` | v / v(baseline), per series | required: the reference time, in the file's own unit |
| `log2_intensity` | 2^v, then as `intensity` | required |

A series whose reference value is missing or zero is left out and listed in the run's `values.<input>.no_reference`.

## Ids

Every output uses ptmweave's canonical ids: `P04637` for a protein or its mRNA, and `P04637-S-15-phospho` for a site.
Gene symbols appear only in display columns (`gene`, `tf_gene`, `target_gene`).

If `GeneID` already holds UniProt accessions, no id table is needed. Otherwise:

```bash
tfopt ids-input --input1 input1.csv --input3 input3.csv      # writes ids_input.csv
ptmweave map ids_input.csv --key key -o ids.csv
tfopt run --ids ids.csv ...
```

An entity that ptmweave does not map with status `ok` (`unknown`, `isoform`, `ambiguous_gene`, `residue_mismatch`) is left
out of the fit and listed in `unresolved_entities.csv` with ptmweave's reason. TFOpt never guesses an id.

## Network

TFOpt fits the `tf->gene` edges of the network whose target is in input3. A TF without any series is dropped with its
edges, as before.

- **Scores are never weights.** Each source's `score_kind` is read from the network's manifest and recorded.
- **Edge signs are recorded, not used.** `network_sign` in the results is the sign in the network. The fitted signs are
  those of β.
- **Provenance.** The run records the network's `input.sha256`, the sha256 of its files and its licence summary. They are in
  `run_config.json`, the workbook's `Metadata` sheet and the bundle.
- **`input.sha256` is the hash of the entity list the network was built from.** Two networks built from one list share it.
  `edges_sha256` tells them apart.
- **No redistribution.** If a source's licence does not allow it, the bundle refers to the network by sha256 and copies
  neither its files nor the edge table. The weight tables still name the TF → target pairs that were fitted. Check the
  licence before you share such a bundle.

Phosphatase edges (sign −1, `enzyme->site`) belong to KinOpt's edge type. So does ptmlink's probability as a prior on α.
TFOpt uses neither.

### The former input4.csv

`input4.csv` (`Source`, `Target`) is not read by a run. Convert it once:

```bash
tfopt convert-input4 input4.csv --ids ids.csv --out network --licence "<licence of the table>" --redistributable
```

Without `--licence` the terms are recorded as unknown: non-commercial, no redistribution. The converter must fill in
`evidence_class`, because the format requires one, and writes `curated`. The manifest notes that the table itself did not
record any evidence.

## Signs of the weights

- **α** is at least 0 and sums to 1 per mRNA: the share of each TF in its target. It has no sign.
- **β** may be negative and sums to 1 per TF. A negative β means that this component (the TF's own level or one of its
  sites) lowers the TF's activity in the model. It is kept as fitted, and it does not prove a mode of regulation.

## Upgrading from 0.2

1. Rename the time columns: `phoskintime convert-times`, or by hand.
2. Declare `time_unit` and `value_type`. Remove `time_points` and `ms_time_points`, or keep them as checks.
3. Map gene names once with `tfopt ids-input` and `ptmweave map`, and set `ids`.
4. Convert `input4.csv` with `tfopt convert-input4`, or build a network with ptmweave, and set `network`.

The model and its solver are unchanged. Results folders of 0.2 can still be read by the analyses.
