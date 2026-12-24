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
| `.knockouts()` | The `knockout_effects` table (a TF removed, parameters fixed, no refit). |
| `.tables()` | Every table of `network_readout`, by name. |
| `.plot_load(top=10)` | A bar chart of the load of the top TFs. |
| `.plot_diagram()` | The model diagram of `analysis.diagrams.make_tfopt_diagram_dot`, with the fit's β bounds. |

Ids are TFOpt's own: TFs and targets are the canonical accessions of the study. `.plot_diagram()` needs Graphviz
(`pixi run -e viz`). Without it, the error says so. The class draws on new matplotlib Figures, and never calls `plt.show()`
or changes the backend.
