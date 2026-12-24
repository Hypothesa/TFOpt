# Use it from Python

`tfopt.TFOpt` is TFOpt for one study folder. It has the same names as `kinopt.KinOpt` where the two tools do the same
thing. It only calls TFOpt's existing functions. Fitting is `api.run(api.load_study(folder))`, and the tables come from
`tfopt.analysis.network_readout`, so the results are the same as from the command line.

```python
from tfopt import TFOpt
from tfopt.examples import write_example_study

folder = write_example_study("my_study", n_starts=2)       # an invented study folder

tfs = TFOpt(folder)                                         # opens on results_tfopt/ if it holds a result
tfs.fit(plots=False, report=False)                          # any RunConfig setting, over those of tfopt.toml
print(tfs.results_dir, tfs.bundle)

load = tfs.load()                                           # the regulatory load of each TF, largest first
print(load[["TF", "n_targets", "total_load_auc_abs"]].head())
target = tfs.contributions()["mRNA"].iloc[0]
print(tfs.contributions(target)[["mRNA", "TF", "alpha", "signed_auc"]])
print(tfs.knockouts().head())
print(tfs.dominant()[["mRNA", "dominant_overall", "dominant_overall_share"]])
print(tfs.check()[["check", "status"]])
print(tfs.verify().ok)
tfs.write_tables("tables")

fig = tfs.plot_load(top=5)                                  # a matplotlib Figure
fig.savefig("tf_load.png")
```

| Method | Returns |
|---|---|
| `TFOpt(study_folder, condition=None)` | The folder. Give `condition` when the data have several. |
| `.fit(**settings)` | `self`, after `api.run(api.load_study(folder, **settings))`. `.result` is the `api.RunResult`. |
| `.results_dir`, `.bundle` | The results folder and the run bundle (`.tfopt.zip`, or None) as Paths. |
| `.load()` | The `regulatory_load` table. |
| `.contributions(target=None)` | The `edge_contributions` table, or its rows for one target mRNA. |
| `.knockouts()` | The `knockout_effects` table, long: one row per (mRNA, TF), the TF removed, parameters fixed, no refit. |
| `.dominant(target=None)` | `target_dominant_regulators`: the dominant TF of each target, overall and early, middle and late. |
| `.effects()` | `regulatory_effect_summary`: per TF, the size and peak of its effect. |
| `.components(tf=None)` | `protein_phosphosite_components`: the protein (or mRNA) and sites that make up a TF's signal. |
| `.bounds()` | `beta_bound_pressure`: each β, flagged at or outside its bounds. |
| `.quality()` | `fit_quality`: MSE, RMSE, MAE and AUCs per target. |
| `.warnings()` | The readout's warnings. |
| `.tables()` | Every table of `network_readout`, by name. |
| `.write_tables(folder)` | Every table of `.tables()` as CSV, as `tfopt readout` writes them. Returns the folder. |
| `.activity()` | The activity of each TF over time (`tf_activity`, as in the run bundle). |
| `.edges(target=None)` | `edge_contributions` with `sign` (of the contribution) and `network_sign` (of the network edge). |
| `.similarity()` | The Fréchet distance of observed and fitted series per target; the summary in `.attrs["summary"]`. |
| `.curves(target=None)` | Observed and fitted mRNA, long: `mRNA`, `time`, `observed`, `fitted`. |
| `.weights()` | `{"alpha": ..., "beta": ...}`, the Alpha Values and Beta Values sheets. |
| `.starts()` | One row per multistart start. |
| `.checks()` | The constraint, KKT and prediction checks of the fit, by name. |
| `.check()` | Before a fit: the checks of `api.validate`, whether the study will run. |
| `.verify()` | `check_bundle` of the run bundle: valid and unaltered. |
| `.plot_load(top=10)` | A bar chart of the load of the top TFs. |
| `.plot_diagram()`, `.plot_constraints()` | The model and constraint diagrams of `analysis.diagrams`, with the fit's β bounds. |
| `.page(mode="contribution")` | The interactive network HTML of `tfopt network`, as a Path (needs gravis). |
| `.figures()` | The figure files the run wrote, as Paths by their place in the results folder. |
| `.report_page()` | The run's `report.html`. |

Ids are TFOpt's own: TFs and targets are the canonical accessions of the study. `.plot_diagram()` and
`.plot_constraints()` need pydot and Graphviz's `dot` program, and `.page()` needs gravis. `pip install "tfopt[viz]"`
installs pydot and gravis. Graphviz is a system package (`apt install graphviz`, `brew install graphviz` or
`conda install -c conda-forge graphviz`). In a clone, `pixi run -e viz` has all three. Without them, the error says what
is missing. The class draws on new matplotlib Figures, and never calls `plt.show()`
or changes the backend.

## Scripts and parallel starts

With `n_jobs` other than 1, the starts run in separate worker processes, which are started fresh (spawn) on every
platform. TFOpt runs them without your script, including a worker that replaces one that died: a script runs once,
with or without an `if __name__ == "__main__":` guard, and a notebook works the same way. A frozen application (built
with PyInstaller, for example) still needs `multiprocessing.freeze_support()`. The workers get only numbers, arrays and
settings. An object defined in the script itself, such as your own class among the arguments of
`run_optimizer_multistart`, cannot reach them. TFOpt then stops before starting the workers and names the object. Move
it to a module, or set `n_jobs = 1`.
