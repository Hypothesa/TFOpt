<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/TFOpt/main/docs/assets/brand/wordmark-dark.svg">
    <img alt="TFOpt: TF effects on mRNA expression" src="https://raw.githubusercontent.com/bibymaths/TFOpt/main/docs/assets/brand/wordmark-light.svg" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/bibymaths/TFOpt/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/bibymaths/TFOpt/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/bibymaths/TFOpt/actions/workflows/deploy-docs.yml"><img alt="Docs" src="https://github.com/bibymaths/TFOpt/actions/workflows/deploy-docs.yml/badge.svg"></a>
  <a href="https://bibymaths.github.io/TFOpt/"><img alt="Documentation" src="https://img.shields.io/badge/docs-bibymaths.github.io%2FTFOpt-1f2a44"></a>
  <a href="https://pixi.sh"><img alt="Pixi" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3a8fd6">
  <a href="https://doi.org/10.5281/zenodo.24690567"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24690567.svg"></a>
</p>

# TFOpt — Transcription Factor Optimization

TFOpt was originally developed by **Philomina Lillie Normann** and subsequently extended and refined by **Abhinav Mishra**, with improvements to computational performance, code consistency, and software architecture.

**Documentation:** <https://bibymaths.github.io/TFOpt/> (configured for this address) ·
[Changelog](docs/CHANGELOG.md) · [Cite](CITATION.cff) · [Security](SECURITY.md) · [Terms of use](TERMS_OF_USE.md) · [Third-party](THIRD_PARTY.md)

TFOpt estimates transcription-factor (TF) contributions to time-resolved mRNA expression. For every target mRNA it
fits how much each of its TFs contributes (α), and for every TF how its protein series and its own phosphosite series
combine into its activity (β):

$$\hat R_j(t)=\max\Big(0,\sum_{i}\alpha_{ji}\big[\beta_{i0}X_i(t)+\sum_s\beta_{is}S_{is}(t)\big]\Big),\qquad
\sum_i\alpha_{ji}=1,\ \alpha_{ji}\in[0,1],\qquad \beta_{i0}+\sum_s\beta_{is}=1$$

$X_i$ is the TF's input1 protein row, else its input3 mRNA; $S_{is}$ are its own input1 phosphosites. β may be
negative within its bounds; padded regulator slots are fixed to zero. The default objective is `loss_type` 5 (MSE plus
an elastic-net penalty on β, scaled to the data) and the default solver is SciPy SLSQP with the constraints and bounds as exact
constraints and analytic JAX gradients (`scipy-slsqp`), run from 64 seeded starts with jitter 0.10, with feasibility
and KKT diagnostics. TFOpt shares KinOpt's architecture and developer workflow; its signals, parameters and diagnostics
are TF-specific. See [TF Optimization](https://bibymaths.github.io/TFOpt/Documentation/tfopt/README.html) and the
[TF base series design note](https://bibymaths.github.io/TFOpt/Documentation/tfopt/tf_series.html).

## Install and run

From a clone of the repository, with [Pixi](https://pixi.sh):

```bash
pixi install
pixi run tfopt example my_study       # a synthetic study folder
pixi run tfopt validate my_study
pixi run tfopt run my_study           # results in my_study/results_tfopt
```

TFOpt installs three commands: `tfopt` (subcommands `run`, `validate`, `bundle`, `readout`, `figures`, `network`,
`similarity`, `diagram`, `example`, `ids-input`, `convert-input4`, `app`), `tfopt-local` (the fit with the options of earlier versions) and
`tfopt-app` (a guided GUI in the browser). The library is `tfopt.api` (`load_study`, `load_config`, `RunConfig`, `validate_inputs`,
`run`, `read_results`). See [Command line](https://bibymaths.github.io/TFOpt/Documentation/cli.html).

The input is one folder, the study folder of PhosKinTime:

- `data.xlsx`: sheets `mrna`, `protein` and `phospho` with one column per time, and `meta` with the time unit and the kind of
  value of each sheet (TFOpt assumes neither).
- `network/`: a [ptmweave](https://github.com/bibymaths/ptmweave) network; its `tf->gene` edges are fitted.
- `tfopt.toml` (optional): settings, in a `[tfopt]` table.

See [Inputs](https://bibymaths.github.io/TFOpt/Documentation/inputs.html).

### Separate files

Instead of a folder, a run can read one `config.toml` that names separate files: the one given with `--config`, else `TFOPT_CONFIG`, else the clone's. Paths resolve
relative to that file. The shipped `config.toml` points at user-supplied inputs in `data/`; it never substitutes the
tutorial data.

- `input1`: TF protein and phosphosite series: `GeneID`, `Psite`, then one column per MS time point. The empty-Psite
  row is the TF's protein series and `S_`/`T_`/`Y_` rows are its phosphosites. A TF without a protein row falls back
  to its input3 mRNA (logged); a TF with neither is excluded with its edges (logged).
- `input3`: mRNA series: `GeneID`, then one column per RNA time point; these are the fit times.
- `network`: a [ptmweave](https://github.com/bibymaths/ptmweave) network folder; its `tf->gene` edges are fitted. A former
  `input4.csv` is converted once with `tfopt convert-input4`.

Time columns are named by their time (`0`, `0.5`, `4`), and `time_unit` and `value_type` must be declared: TFOpt assumes
neither. `GeneID` holds UniProt accessions, or names that `ids` (from `ptmweave map --key`) maps to them. input1 series are
taken at the RNA times by actual time. See [Inputs](https://bibymaths.github.io/TFOpt/Documentation/inputs.html).

Results go to the results folder: the workbook `tfopt_results.xlsx` (Alpha Values, Beta Values with `Source`,
Residuals, Observed, Estimated, Optimization Results, KKT Diagnostics, KKT Multipliers, Prediction Check, Entities, Metadata), `multistart_summary.csv`,
`multistart_params.npz`, `diagnostics.json`, `run_config.json`, fit plots, fit-analysis figures, LaTeX tables,
`report.html` and the run bundle `<results>.tfopt.zip`. Use a new results folder for each run.

| Setting | Default |
|---|---|
| `method` | `scipy-slsqp` (exact constraints). The JAXopt methods (`lbfgsb`, `projected-gradient`, `non-negative`, `unconstrained`) are approximate: they may stop before the optimum when the problem is ill-conditioned |
| `n_starts`, `jitter_scale` | 64, 0.10 |
| `seed`, `start_seed` | 123, 0 |
| `loss_type` | 5 (elastic net) |
| β bounds | −4, 4 |
| `tf_protein_source`, `ms_alignment` | `protein_then_mrna`, `by_time` |
| `network`, `time_unit`, `value_type` | required, no default |

See the [Configuration Reference](https://bibymaths.github.io/TFOpt/Documentation/configuration.html).

## Regulatory readout

`tfopt readout`, `tfopt figures`, `tfopt network`, `tfopt similarity` and `tfopt diagram` analyse a fitted results
folder without refitting: signed TF contributions, TF protein/phosphosite components, target dominance, regulatory
loads, fixed-parameter TF-removal sensitivity, the directed TF → mRNA network, the Fréchet distance between observed
and estimated series, and model diagrams. Missing required signals are reported, never replaced with zeros. gravis,
Graphviz and pydot (for `network` and `diagram`) are in the optional `viz` environment.

## Development

```bash
pixi install -e dev
pixi run -e dev check-import
pixi run -e dev test
pixi run -e dev test-cov
TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local    # the tutorial dataset end to end
pixi run -e docs docs-build                                  # executes the tutorials, then builds the site
pixi run -e docs docs-serve
```

The documentation (Zensical, `zensical.toml`) lives in `docs/`; the tutorials are the notebooks
`notebooks/00`–`10`, executed and rendered into `docs/tutorials/` by `tools/build_tutorials.py` when the site is built.
The brand marks in `docs/assets/brand/` are generated by `tools/build_brand.py`. The use cases of the documentation
(`docs/examples/`) are run by the test suite.

## Provenance

TFOpt was extracted from the integrated PhosKinTime source into an independent package; the upstream scientific
implementation and comments keep Philomina Lillie Normann's authorship and Abhinav Mishra's subsequent work. See
[Architecture](https://bibymaths.github.io/TFOpt/Documentation/architecture.html#provenance-and-migration) for the
migration record.

## Citation

Cite TFOpt with [CITATION.cff](CITATION.cff) or its Zenodo DOI
[doi:10.5281/zenodo.24690567](https://doi.org/10.5281/zenodo.24690567) (all versions; resolves to the latest).
Each release is archived on Zenodo with its own DOI; 0.3.0 is
[doi:10.5281/zenodo.25543058](https://doi.org/10.5281/zenodo.25543058).

## License

BSD-3-Clause, see `LICENSE`.
