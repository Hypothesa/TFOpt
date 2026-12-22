# Data Processing

The `tfopt.processing` package checks TFOpt's input tables, maps TF → target edges and selects each TF's series. The
top-level `processing` package of a clone is an alias of it (the same modules, kept for scripts in the repository; the
distribution ships `tfopt.processing`).

---

## Package Structure

```text
tfopt/processing/
├── __init__.py
├── cleanup.py
├── ids.py
├── map.py
├── prepare.py
├── ptmweave_net.py
├── tfseries.py
└── timecols.py
```

---

## Inputs

| File | Columns | Content |
|---|---|---|
| `input1` | `GeneID`, `Psite`, one column per MS time point | TF protein and phosphosite series. The row with an empty `Psite` is the TF's protein series; rows with `S_`/`T_`/`Y_` sites are its phosphosites |
| `input3` | `GeneID`, one column per RNA time point | mRNA series: the targets, and the mRNA fallback of a TF without a protein row |
| `network` | ptmweave network folder | Regulation edges: the `tf->gene` edges, TF → target mRNA |

Time columns are named by their time; the time unit and the kind of value are declared ([Inputs](../inputs.md)).
`tfopt validate` (library: `tfopt.api.validate`) checks the inputs before a run. Use the tutorial data
(`notebooks/data/`) or `tfopt example` as examples.

---

## Reading the declared inputs

- `tfopt.processing.timecols` parses time headers, refuses `x1 … xN` and converts units to minutes.
- `tfopt.processing.ids` parses canonical ids, writes the entity table for `ptmweave map` and reads its output.
- `tfopt.processing.ptmweave_net` reads a `ptmweave-network/1` folder, selects its `tf->gene` edges and converts a former
  `input4.csv`.
- `tfopt.processing.prepare` puts these together: `prepare_inputs` returns the tables the model reads (canonical ids,
  minutes, linear fold changes, edges) with a record of every conversion and of the entities left out.

---

## `tfopt.processing.cleanup`

`validate_timeseries(frame, metadata)` checks the metadata columns and that the time-series values are numeric and
finite, and returns the time columns. It never rescales or normalizes the data.

---

## `tfopt.processing.map`

`regulation_map(frame)` maps `Source` TFs to `Target` genes, keeping the input edge order and dropping duplicate edges.
Targets without a measured valid regulator are excluded by the filtering stage (`tfopt.local.optcon.filter`) before the
padded arrays are built, and logged.

---

## `tfopt.processing.tfseries`

Selects each TF's base series and sites (T6, [design note](../tfopt/tf_series.md)) and aligns input1 to the RNA times
(T6c):

- `build_tf_series` uses the TF's input1 protein row (empty Psite) as its base series; without one, the TF's input3
  mRNA, which is logged. The TF's own `S_`/`T_`/`Y_` rows are its sites; a TF with neither protein nor mRNA is fitted from them
  alone. A TF without any series is excluded together with its edges, also logged.
- `align_to_rna` takes an input1 series at the RNA times by actual time: copied where the MS grid has the time,
  PCHIP-interpolated over the full MS grid otherwise (`ms_alignment = "by_time"`); `"legacy_position"` keeps the
  earlier positional pairing of the last columns, for control runs only.
- `gap_notes` says in words what each incomplete series means for its TF.
- `log_tf_sources` logs the source of every TF's series and the edges dropped.

---

## Outputs

`tfopt.processing` returns tables and arrays to `tfopt.local` and `tfopt.api`. A run writes the prepared tables to
`<results>/inputs/`; `convert_input4` writes a network folder.
