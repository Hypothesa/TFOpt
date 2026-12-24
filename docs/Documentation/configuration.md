# Configuration Reference

For a [study folder](inputs.md) (`tfopt run my_study`), settings are optional: `tfopt.toml` in the folder is read
automatically. It has the `[tfopt]` table below without the input keys, and each setting left out has the default of
`RunConfig`. `--config` replaces it. In any other
`config.toml`, `study = "<folder>"` in `[tfopt]` names a study folder in place of the input keys, and `condition` names
the condition to fit.

For separate files TFOpt reads one `config.toml` per run: the file given with `--config` (`tfopt run`, `tfopt-local`, alias `--conf`),
else the file named by the environment variable `TFOPT_CONFIG`, else, in a clone, the repository's `config.toml`.
Without one, a run stops with an error. `tfopt.api.load_config(path, **overrides)` reads `[paths]`, `[tfopt]` and
`[tfopt.modes.local]` (the mode table overrides `[tfopt]`) into a `RunConfig`; library code can also build a
`RunConfig` directly, without a file. Nothing is read from the configuration at import.

The shipped `config.toml` points at user-supplied inputs in `data/`; it does not fall back to the tutorial data.
The tutorials use [`notebooks/data/toy.toml`](https://github.com/bibymaths/TFOpt/blob/main/notebooks/data/toy.toml)
(`TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`). No production inputs are bundled.

---

## `[paths]`

Paths are relative to the folder of `config.toml` unless absolute.

| Key | Default | Description |
|---|---|---|
| `data_dir` | `data` | Folder with the input files and the network |
| `results_dir` | `results` | Output folder of a run (workbook, multistart files, plots, report, bundle, logs) |
| `logs_dir` | `results/logs` | Log folder of tools that run outside a fit; a run logs to `<results_dir>/logs`, so the log belongs to the run and goes into its bundle |
| `ode_data_dir` | `data/ode` (`results/ode` in the shipped file) | Target of the optional workbook copy (`copy_to_ode_data_dir`) |

Use a new `results_dir` for each run: outputs in an existing folder are overwritten.

---

## `[tfopt]`

| Key | Default | Description |
|---|---|---|
| `input1` | `input1.csv` | TF protein and phosphosite series: `GeneID`, `Psite` (empty for the protein row; `S_`/`T_`/`Y_` for sites), then one column per MS time point |
| `input3` | `input3.csv` | mRNA series: `GeneID`, then one column per RNA time point. The targets, and the mRNA fallback of a TF without a protein row |
| `network` | **required** | ptmweave network folder (`ptmweave-network/1`); its `tf->gene` edges are fitted. The former `input4` is refused: convert it with `tfopt convert-input4` |
| `ids` | none | Output of `ptmweave map --key key`, when `GeneID` holds names instead of UniProt accessions |
| `time_unit` | **required** | Unit of the time columns: `s`, `min` or `h`; one value, or `{input1 = "min", input3 = "h"}` |
| `value_type` | **required** | `linear_fc`, `log2_fc`, `intensity` or `log2_intensity`; one value, or one per file |
| `baseline` | none | Reference time of an intensity, in the file's own unit; required for the intensity types |
| `out_file` | `tfopt_results.xlsx` | Results workbook name |
| `time_points` | input3's times | Optional check, in minutes: if set, it must equal the times named by input3's columns (the fit times) |
| `ms_time_points` | input1's times | The same check for input1 |
| `ms_alignment` | `by_time` | How input1 series are taken at the RNA times: `by_time` (copied where the MS grid has the time, PCHIP-interpolated over the MS grid otherwise) or `legacy_position` (the last columns, positionally; control runs only, logged with a warning) |
| `tf_protein_source` | `protein_then_mrna` | The base series $X_i$ of each TF: `protein_then_mrna` (its input1 protein row, else its input3 mRNA; a TF with neither is fitted from its phosphosites), `mrna`, or `legacy_first_site` (its first phosphosite row, the behaviour before T6; control runs only). See [TF Base Series](tfopt/tf_series.md) |
| `fill_gaps` | `false` | Fill a missing protein or phosphosite value between two measured times instead of leaving the series out. See [Missing data](inputs.md#missing-data) |
| `tf_data_fallback` | `drop` | A TF without any series: `drop` (its edges; the α of its targets are marked conditional), `error` or `drop_targets`. See [Missing data](inputs.md#missing-data) |
| `baseline_share` | `false` | Fit a baseline share b per target. See [Baseline share and penalties](#baseline-share-and-penalties) |
| `alpha_uniform_strength`, `beta_uniform_strength`, `derivative_strength` | none (off) | Optional penalties; each is off unless set to a number above 0. See [Baseline share and penalties](#baseline-share-and-penalties) |
| `lower_bound`, `upper_bound` | -4.0, 4.0 | Bounds of β (α is always between 0 and 1) |
| `loss_type` | 5 | 0 MSE, 1 MAE, 2 soft L1, 3 Cauchy, 4 arctan, 5 elastic net, 6 Tikhonov (see [Metrics](metrics.md)) |
| `prediction_transform` | `clip` | Transform of the summed prediction, in the objective and in Estimated: `clip` (max(0, x); its gradient is zero where the prediction is below zero), `none` (predictions may be negative) or `softplus` (log(1 + exp(x)), smooth and positive). Recorded in the Optimization Results sheet ("Prediction transform"), `diagnostics.json` and the run bundle; fit-analysis applies the transform a workbook records (clip for older workbooks) |
| `start_seed` | 0 | Seed of the starting values (α, β) drawn before the multistart; recorded in `diagnostics.json` |
| `copy_to_ode_data_dir` | `false` | Also copy the results workbook into `paths.ode_data_dir`; an existing file there is never overwritten |

TFOpt has no built-in time grid: times come from the column names of the data files. The shipped `config.toml` declares
neither `time_unit` nor `value_type`, so a run with it stops until you do. See [Inputs](inputs.md) for the conversions.

## Baseline share and penalties

Each of these is off by default; with all of them off a fit gives the same α, β and objective as TFOpt 0.3. They
carry KinOpt's names (issue #22 of KinOpt; #26 of TFOpt).

**Baseline share** (`baseline_share = true`, `--baseline-share`). Each target gets a share $b_i$ that does not change:

$$\hat m_i(t) = \mathrm{transform}\Big(b_i + (1 - b_i)\sum_{TF} \alpha_{i,TF}\, A_{TF}(t)\Big),\qquad
0 \le b_i \le 1,\quad \sum_{TF}\alpha_{i,TF} = 1.$$

It is fitted as one more regulator of every target, a series of ones, so the bounds and the sum-to-one constraints are
those of any fit, and the prediction stays 1 where every series is 1. The results give the TFs' α (summing to 1 over
the TFs, as without the setting) and $b_i$ apart: Alpha Values `Baseline Share`, and `Baseline High` above 0.95 (the
TFs explain almost nothing of that target). The KKT sheets keep the fitted vector, the baseline included. The
reconstruction and the knockouts of the analyses add $b_i$. `multistart_params.npz` holds every start's α over the
TFs and β (`X`, `params`), and $b_i$ apart (`baseline_share`): a reader that rebuilds predictions from it must add
$b_i$. With losses 5 and 6 the regularisation of β includes the baseline's β (fixed at 1): the objective is then
larger by a constant, the fit is the same, and objectives are comparable only between runs with the same setting.
Not with `alpha_uniform_strength`.

**Penalties.** Each is added to the objective when its strength λ is set, scaled by $s$ = `penalty_scale` (the mean over
the targets of the variance over time of the observed mRNA, as the penalties of losses 5 and 6):

| Setting | Term |
|---|---|
| `alpha_uniform_strength` | $\lambda_\alpha s \sum_{i,TF} (\alpha_{i,TF} - 1/\lvert TF(i)\rvert)^2 / n_\text{targets}$: towards equal shares of a target's TFs |
| `beta_uniform_strength` | $\lambda_\beta s \sum (\beta_{TF,j} - 1/\lvert S(TF)\rvert)^2 / n$: towards equal β, over the $n$ TFs with several series |
| `derivative_strength` | $\lambda_d s\, \mathrm{mean}\big((\dot m - \dot{\hat m})^2\big) / v$: slopes between successive RNA times, time as a fraction of the span (λ has no unit), $v$ the mean variance of the observed slopes |

With the squared-error losses (0, 5, 6) the same strength gives the same weights whatever the size of the changes in
the data. The gradients are JAX's, exact. Each strength and $s$ are recorded (`run_config.json` `loss`), and each
term's value at the fit (`diagnostics.json` `penalty_term_*`, Optimization Results). No strength has a default: choose it
for your data and compare the fits, for example by cross-validation over the RNA times.

## `[tfopt.modes.local]`

| Key | Default | Description |
|---|---|---|
| `method` | `scipy-slsqp` | Solver (see below) |
| `n_starts` | 64 | Number of multistart starts |
| `jitter_scale` | 0.10 | Jitter of the starting values as a fraction of each bound's span (`jitter_frac` is accepted as the earlier name; not both) |
| `seed` | 123 | Seed of the multistart draws |
| `p_random` | 0.3 | Probability that a start is drawn uniformly within the bounds instead of jittered |
| `maxiter` | 20000 | Solver iteration cap |
| `tol` | 1e-10 | Solver tolerance (SLSQP `ftol`) |
| `feasibility_tol` | 1e-8 | Constraint residual up to which a fit counts as feasible |
| `acceptance_tol` | 1e-10 | Constraint residual up to which a start is accepted |
| `n_jobs` | -1 | Parallel worker processes for the starts (-1: all cores; 1: sequential in this process) |
| `threads_per_worker` | 1 | XLA/OpenMP/BLAS threads per worker |
| `allow_nonsmooth` | `false` | Allow the quasi-Newton methods (`lbfgsb`, `unconstrained`) on the nonsmooth losses 1 and 5 |

The defaults above are those of `RunConfig` and of the shipped `config.toml`. A `config.toml` that does not set
`method`, `n_starts`, `jitter_scale`, `seed`, `maxiter`, `tol` or `n_jobs` gets the values in effect before these
keys existed (`tfopt.api.LEGACY_DEFAULTS`: `lbfgsb`, 4 starts, 0.05, seed 0, 1000 iterations, tol 1e-7, one job), so
older configurations keep their behaviour.

### Solver methods (`method`)

| Method | Constraints | Notes |
|---|---|---|
| `scipy-slsqp` (default) | Exact: Σα = 1 per target over its real edges, Σβ = 1 per TF, and the bounds | SciPy SLSQP with the objective gradient from JAX and the exact Jacobian of the linear constraints; no finite differences |
| `lbfgsb` | Exact, by a feasible box parameterization (sequential bounded allocation) | JAXopt LBFGSB; success also requires original-parameter projected stationarity, with a ProjectedGradient refinement where the box solver stops at a collapsed stick |
| `projected-gradient` | Exact, by projection on each bounded affine-sum group | JAXopt ProjectedGradient; supports signed β; projected subgradient behaviour for nonsmooth losses |
| `non-negative` | As `projected-gradient`, with β restricted to ≥ 0 | JAXopt |
| `unconstrained` | None; feasibility is measured and reported | JAXopt LBFGS |

Aliases: `l-bfgs-b` → `lbfgsb`, `projectedgradient` → `projected-gradient`, `lbfgs` → `unconstrained`. Bare `SLSQP`
and `trust-constr` are rejected with an error (the SciPy driver is named `scipy-slsqp`); there are no silent
substitutions and no evolutionary methods.

The JAXopt methods are approximate: when several regulators have similar series the problem is ill-conditioned, and
they may stop before the optimum. Check the KKT verdict of the run, or use `scipy-slsqp` (see
[TF Optimization](tfopt/README.md#solvers)). MAE (1) and elastic net (5) are nonsmooth: the quasi-Newton methods
refuse them unless `allow_nonsmooth = true`.

### Multistart

The first start is the starting values (drawn with `start_seed`); every further start is drawn from one generator
seeded with `seed`: with probability `p_random` uniformly within the bounds, otherwise by jittering the starting
values (`jitter_scale`), then projected onto the feasible set. Starts run in parallel worker processes (`n_jobs`,
`threads_per_worker`); each start keeps its draw. Parallel and sequential results are bit-identical when the
sequential run uses as many BLAS threads as each worker (one, by default: for example `OPENBLAS_NUM_THREADS=1`).
With more BLAS threads, a multithreaded BLAS can change the last bits (about 1e-16) of a result. The workers
are started without the calling script, so a script needs no `if __name__ == "__main__":` guard (see
[Use it from Python](python.md#scripts-and-parallel-starts)).

A start is **accepted** if it succeeded, its measured constraint residual is ≤ `acceptance_tol` and its KKT verdict
passes. The workbook holds the best start: accepted starts first, by objective; then the rest (feasible before
infeasible, successful before failed). Each start's `accepted` flag, seed label and KKT residuals are in
`multistart_summary.csv`; `diagnostics.json` has them for the selected start.

---

## Command-line options

`tfopt run` takes the settings with hyphens (`--n-starts`, `--loss-type`, …); `tfopt-local` keeps the underscore
options of earlier versions (`--lower_bound`, `--upper_bound`, `--loss_type`, `--prediction_transform`, `--method`,
`--copy_to_ode_data_dir`). Both take `--config PATH`. See [Command line](cli.md).

---

## Configuration Consumers

| Section or file | Consumer |
|---|---|
| `config.toml` | `config_loader.py` (finds it), `tfopt.api.load_config` (reads it into a `RunConfig`) |
| `[paths]`, `[tfopt]`, `[tfopt.modes.local]` | `tfopt.api.load_config` (used by `tfopt run`, `tfopt validate`, `tfopt-local` and the GUI); `tfopt.local.config.constants` (read on first use) |
| `run_config.json` of a results folder | `tfopt.analysis.load_run` and the readout subcommands (inputs, time grids, β bounds, alignment of the run) |
| `config.logconf`, `tfopt.local.config.logconf` | Logger setup |
