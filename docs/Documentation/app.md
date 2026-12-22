# The TFOpt app

`tfopt-app` is a guided GUI in the browser: it takes you from a study folder to the fitted α and β, their checks and
the run bundle, one step at a time. It calls the same library functions as the command line (`tfopt.api`), so a run
in the app gives the same results as `tfopt run` with the same settings. It mirrors KinOpt's `kinopt-app`, with
TFOpt's inputs, settings and outputs.

## Start

```bash
tfopt-app --workdir ~/tfopt-app          # in a clone: pixi run tfopt-app --workdir ~/tfopt-app
tfopt app --workdir ~/tfopt-app          # the same, through the tfopt command
```

The command prints a link such as `http://127.0.0.1:43517/?token=…` and opens it in the browser (`--no-browser`
only prints it). Stop the app with Ctrl+C (a running fit is cancelled).

- **Working folder** (`--workdir`, default `./tfopt-app`): uploads are stored in `inputs/`, every run in `runs/<run id>/`. The app reads and writes nothing outside this folder.
- **Local only.** The app listens on 127.0.0.1 on a free port (`--port` to choose one). The link carries a random
  token for this session; every request without it is refused, so other users of the same machine cannot use your app.
  Do not share the link.
- **Uploads:** `.zip` for a study folder or a network, `.csv` for separate data files and ids, `.toml` for a configuration, at most 50 MB each
  (`--max-upload-mb`).
- **Settings from a configuration** (`--config config.toml`; by default `TFOPT_CONFIG`, or in a clone the
  repository's `config.toml`): its settings pre-fill the configuration step and are used for every setting you leave
  unchanged. Its paths are not used.

## 1. Inputs

Choose your study folder as a zip, or click **Use the example** (the synthetic study of `tfopt example`: random values that
show every case of the model, for trying the app). The folder holds `data.xlsx` and `network/`; see [Inputs](inputs.md). The
time unit and the kind of value are read from it. Name the condition to fit if the data have several.

Under **Use separate files instead** you can give the files one by one:

| File | Content |
|---|---|
| input1 (CSV) | TF protein rows (empty `Psite`) and phosphosites (`S_`, `T_`, `Y_`); time columns named by their time |
| input3 (CSV) | mRNA: the targets, and the stand-in for a TF without a protein row |
| network (zip) | A ptmweave network folder, zipped; its `tf->gene` edges are fitted |
| ids (CSV, optional) | Output of `ptmweave map --key key`, when `GeneID` holds names |

The files are copied to `inputs/` in the working folder; files already there are offered again when the app restarts.

**Declarations (separate files).** Give the time unit and the kind of value of the files, and the reference time for an intensity. Nothing
is assumed: validation stops without them. See [Inputs](inputs.md). An uploaded `config.toml` supplies its settings and
declarations; its paths are ignored.

## 2. Validation

The checks of `tfopt validate`: required columns, time columns and declarations, ids, the network, numeric and finite values,
duplicated input1 rows, input1 `Psite` labels, duplicated input3 rows, unresolved entities, TFs without any
series (excluded with their edges), targets a run would drop, and the coverage: targets to fit, TFs by the source of
their base series (protein row, mRNA, first site or sites only) and the edges used. The edges and targets a run would drop are
listed. An error must be fixed (in the files or the declarations) before the run can be configured.

## 3. Configuration

The settings start at the defaults of `tfopt.api.RunConfig`, replaced by those of an uploaded config.toml or of the
example (**Reset** returns to these). The main ones are shown first: solver, number of
starts, loss (0 MSE, 1 MAE, 2 soft L1, 3 Cauchy, 4 arctan, 5 elastic net, 6 Tikhonov), prediction transform, the
bounds of β and the TF protein source. The rest are under **Advanced options**: MS alignment, jitter, seeds and share
of uniform starts of the multistart, iteration cap and tolerance, parallel workers and threads, the feasibility and
acceptance tolerances, and whether to draw plots, run the fit analysis and write the HTML report. Paths cannot be set
here: the run always reads `inputs/` and writes to `runs/<run id>/` in the working folder. When the run starts, the
inputs are validated again with these settings, and a run whose inputs fail is refused.

## 4. Run

The run starts in its own process. The page shows how many starts have finished, the best objective so far, the time
and the end of the run's log (the working folder appears as `<workdir>`; the console output of the run is kept in
`runs/<run id>/logs/console.txt`). **Cancel the run** stops it and its worker processes. When it finishes, the page
states the selected start and whether it is accepted (converged, feasible and passing the KKT check), not only
converged.

## 5. Results

The objective of the selected start (with its loss type), SSE and R², whether the fit converged, its constraint
violation and whether it is accepted, how many starts succeeded, were feasible and were accepted, how many constraint
checks and KKT conditions passed, and the number of TFs by base-series source. The results are read from the run's
folder with `tfopt.api.read_results`. The tables:

| Tab | Content | Source |
|---|---|---|
| Objective and metrics | losses, fit metrics, convergence and KKT summary of the selected fit | `diagnostics.json` |
| Convergence | per start, ranked as the selection ranks them (accepted first, then objective): objective, distance from the best, success, feasibility, constraint violation, KKT verdict, accepted, iterations, runtime | `multistart_summary.csv` |
| Starts | per start, as written by the run | `multistart_summary.csv` |
| Constraint checks | \|Σα − 1\| and α in `[0, 1]` per target; \|Σβ − 1\| and β in `[lower_bound, upper_bound]` per TF; passed if at most `feasibility_tol` | workbook (Alpha Values, Beta Values) |
| α (TF → target) | one row per TF → target edge | workbook, Alpha Values |
| β (TF and sites) | the TF-level β and the β of each site, with the `Source` column (protein, mRNA or site) | workbook, Beta Values |
| TF sources | number of TFs whose base series is the protein row, the mRNA or the first site, and those fitted from their sites only | `run_config.json` |
| KKT | stationarity, primal and dual feasibility, complementary slackness | workbook, KKT Diagnostics |
| KKT multipliers | equality and active-bound multipliers | workbook, KKT Multipliers |
| Negative predictions | per target, the smallest summed prediction before the transform and its negative time points | workbook, Prediction Check |

**Download** saves the run bundle (`<run id>.tfopt.zip`), when the run wrote one: the run's tables, the workbook, the
inputs, the resolved configuration and the log; check it with `tfopt bundle --check`. When no bundle was written the
download is not offered and the results stay in `runs/<run id>/`. The app draws no figures; with plots enabled the
run writes them to its folder as `tfopt run` does.
