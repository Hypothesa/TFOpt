# Inputs: one study folder

TFOpt reads one folder. It is the study folder of PhosKinTime, so the same folder feeds both tools:

```text
my_study/
├── data.xlsx        # sheets mrna, protein, phospho and meta
├── network/         # a ptmweave network folder
├── ids.csv          # optional, with ids_input.csv: only if the rows hold gene names
├── tfopt.toml       # optional: TFOpt's settings
├── config.toml      # optional: PhosKinTime's; TFOpt reads its [study] table
└── mechanism.toml   # optional: its [[observables]] name other sheets
```

```bash
tfopt validate my_study
tfopt run my_study          # results in my_study/results_tfopt
```

TFOpt only reads your files. It writes nothing into the folder except `results_tfopt/` (or the folder given with
`--results-dir`) and, when you ask for it, `ids_input.csv`.

## data.xlsx

| Sheet | Columns |
|---|---|
| `mrna` | `protein`, optional `gene`, then one column per time |
| `protein` | the same |
| `phospho` | `protein`, `residue`, `position`, `ptm` (or `site`, such as `S15`), then one column per time |
| `meta` | one row per sheet: `sheet`, `time_unit`, `value_type`, and `baseline` for an intensity |

The `mrna` sheet is required, and at least one of `protein` and `phospho`. `protein` holds a UniProt accession. A `ptm_id`
column with canonical ids can replace the identifying columns. Optional columns are `condition` and `replicate`; `sd` is
not used.

- **Replicates** are averaged, after each is converted to linear fold changes.
- **Conditions:** TFOpt fits one. If the data have several, choose with `--condition`.
- **Missing values and missing series:** see [below](#missing-data).
- **`state` rows** (combination states of a protein) are left out and listed: they are not abundances.
- **Protein and phospho** must be measured at the same times. The mRNA can have its own.
- **Other modifications** than phosphorylation of S, T or Y are left out and listed. Select rows of a mixed sheet with
  `where = { ptm = "phospho" }` in `mechanism.toml`.

`time_unit`, `value_type` and `baseline` can also stand in `config.toml` as `[study.sources.<sheet>]`. A missing declaration
is an error, and so are two that disagree.

A layer can also come from a **ptmcurve bundle**: `bundle = "<folder>"` in its `[[observables]]` entry of `mechanism.toml`,
in place of a sheet. TFOpt reads it as PhosKinTime does (formats 2 and 3, ptmcurve 0.4.0 to 0.5.x):

- **Only the measurements** are read: the rows of `observations.csv` with `used = true`. The smooth curve (`curves.csv`) is
  never read.
- **Declarations:** `metadata.json` (`dataset.time_unit`, `dataset.value_type`) declares the values, or
  `[study.sources."<folder>"]` in `config.toml`; they must agree.
- **Reference time** of an intensity: `ref_time` in `contrasts.csv`, else `statistics.ref_time` in `metadata.json` (null:
  each series' first time).
- **Ids:** each row's `ptm_id` (a site layer) or `protein` (format 3). In format 2, they come from `ids.csv` in the bundle
  folder (`ptmweave map --key site_id`), else from `site_id` itself. A row without an id is left out and listed.
- **Technical replicates** become the replicate `<replicate>.<tech_replicate>`. Replicates are then averaged, as in a sheet.

The bundle's files are recorded with their sha256 in the run's study record. A layer with both a bundle and a sheet is an
error.

TFOpt refuses with a clear message: a study without a network, a sheet that feeds no layer, and a network stored by reference whose tables are not in the folder. For the
last one, the message shows the command that builds it.

## Missing data

TFOpt uses what was measured for each TF, and says so. It never guesses a series.

| Measured for the TF | Its activity is built from | `Source` in the results |
|---|---|---|
| Protein, with or without sites | the protein and its sites | `protein` |
| mRNA, no protein | the mRNA in place of the protein, and its sites | `mrna` |
| Phosphosites only | its sites alone; their β sum to 1 (since 0.3.2, before: dropped) | `site` on every row |
| Nothing | nothing: the TF and its edges are dropped | |

- **A dropped TF changes the other weights.** The α of its targets still sum to 1, over the TFs that are left. Read them as
  shares among those TFs: Alpha Values marks them (`Conditional` true), and so does the bundle (`edge_weights.conditional`).
  `tfopt validate` lists the dropped edges and the targets that lost a TF.
- **`tf_data_fallback`** (`--tf-data-fallback`, KinOpt's `kinase_data_fallback`) says what a TF without any series does:
  `drop` (the default, as above), `error` (the run stops and names the TFs and their targets) or `drop_targets` (every
  target that loses a TF is left out, so no α is conditional). `run_config.json` and the bundle manifest record what was
  done (`tf_data`: the TFs with and without data, the edges not fitted, the conditional and the dropped targets).
- **A TF with one series** (its protein, its mRNA or a single site) has β = 1 by its constraint, not from the data:
  Beta Values `Status` is `fixed_single_series` for it and `fitted` for a TF with several series
  (`regulator_weights.beta_status` in the bundle).
- **A TF that regulates its own gene** is listed (`tfopt validate`, the log, `tf_data.own_gene_edges`). When its series
  is that gene's mRNA, the model fits the mRNA with itself: read that α with care.
- **A target without mRNA**, or whose TFs are all dropped, is not fitted.
- **PhosKinTime can keep other edges.** For a TF without phosphosites in its kinase network it uses the mRNA by default, and drops
  the TF's edges if there is none. TFOpt fits such a TF from its protein or its sites. Compare the two lists of edges before
  you use TFOpt's α there.

**A missing value** (a gap) takes the whole series out: the TF then falls to the next row of the table. `tfopt validate` and the
log name the series, the time and what is used instead. A time at which no series of the sheet has a value is ignored. In
[separate files](#separate-files), a gap is an error.

With `--fill-gaps` (`fill_gaps = true`) a gap in a protein or phosphosite series is filled instead, from the values before and after
it (PCHIP in time, on linear fold changes):

- only between two measured times: a missing first or last value is never filled;
- never in the mRNA: those are the values the model is fitted to;
- each filled value is named in the log and in `run_config.json` (`gaps`). Check them: a long gap is filled as well as a short one.

## Gene names instead of accessions

```bash
phoskintime study map my_study       # writes ids_input.csv and ids.csv with ptmweave
```

The commands `phoskintime study` and `phoskintime convert-times` need PhosKinTime 0.7.2 or later.

Without PhosKinTime, `tfopt ids-input my_study` writes the same `ids_input.csv`, and
`ptmweave map my_study/ids_input.csv -o my_study/ids.csv` maps it. If the rows of any sheet change, repeat the step: an id
table that does not list the same entities is refused, as in PhosKinTime and KinOpt.

## Settings

Every setting has a default. Change one with an option (`--n-starts 16`), or in `tfopt.toml` in the study folder, which is
read automatically:

```toml
[tfopt]
n_starts = 16
condition = "treated"
```

The file has the format of a `--config` file, without inputs and paths. `--config other.toml` replaces it, and options on
the command line win over both. The study's `config.toml` belongs to PhosKinTime: a `[tfopt]` table there is refused. See
[Configuration](configuration.md).

## Separate files

Instead of a folder, a run can read two CSV files and one network, as earlier versions did. The rules for times, values,
ids and networks below hold for both.

| Input | Setting | Content |
|---|---|---|
| input1 | `input1` | TF protein and phosphosite series: `GeneID`, `Psite` (empty for the protein row, else `S_10`), then one column per time |
| input3 | `input3` | mRNA series: `GeneID`, then one column per time |
| network | `network` | A ptmweave network folder (`ptmweave-network/1`), Parquet or CSV |
| ids | `ids` | The output of `ptmweave map --key key`; only needed when `GeneID` holds names instead of accessions |

A `gene` column is allowed in both data files. It is for display only.

## Times

Time columns are named by their time: `0`, `0.5`, `4`, `960`. Declare the unit with `time_unit` (`s`, `min` or `h`), one
for both files or one per file (per sheet in a study's `meta`):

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
| `intensity` | v / v(baseline), per series | required: the reference time, in the file's own unit (in a study also `first`) |
| `log2_intensity` | 2^v, then as `intensity` | required |

A series whose reference value is missing or zero is left out and listed in the run's `values.<input>.no_reference`.

## Ids

Every output uses ptmweave's canonical ids: `P04637` for a protein or its mRNA, and `P04637-S-15-phospho` for a site.
Gene symbols appear only in display columns (`gene`, `tf_gene`, `target_gene`).

If `GeneID` already holds UniProt accessions, no id table is needed. Otherwise, for separate files:

```bash
tfopt ids-input --input1 input1.csv --input3 input3.csv      # writes ids_input.csv
ptmweave map ids_input.csv --key key -o ids.csv
tfopt run --ids ids.csv ...
```

An entity that ptmweave does not map with status `ok` (`unknown`, `isoform`, `ambiguous_gene`, `residue_mismatch`) is left
out of the fit and listed in `unresolved_entities.csv` with ptmweave's reason. TFOpt never guesses an id.

## Network

TFOpt fits the `tf->gene` edges of the network whose target is in input3. A TF without any series is dropped with its
edges ([Missing data](#missing-data)).

- **Scores are never weights.** Each source's `score_kind` is read from the network's manifest and recorded.
- **Edge signs are recorded, not used.** `network_sign` in the results is the sign in the network. The fitted signs are
  those of β.
- **Provenance.** The run records the network's `input.sha256`, the sha256 of its files and its licence summary. They are in
  `run_config.json`, the workbook's `Metadata` sheet and the bundle.
- **`input.sha256` is the hash of the entity list the network was built from.** Two networks built from one list share it.
  `edges_sha256` tells them apart: it is the sha256 of the edge table that was read (`edges_file`: `edges.parquet` if
  present, else `edges.csv`). PhosKinTime compares it with the study's network and refuses a result of another network.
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

1. Rename the time columns: `phoskintime convert-times` (PhosKinTime 0.7.2 or later), or by hand.
2. Declare `time_unit` and `value_type`. Remove `time_points` and `ms_time_points`, or keep them as checks.
3. Map gene names once with `tfopt ids-input` and `ptmweave map`, and set `ids`.
4. Convert `input4.csv` with `tfopt convert-input4`, or build a network with ptmweave, and set `network`.
5. Refit results of losses 5 (the default) and 6: their penalty is now scaled to the data (`loss_version` 2, see
   [Metrics](metrics.md)). `loss_type = 0` is unchanged.

The model, its constraints and its solver are unchanged. Results folders of 0.2 can still be read by the analyses.
