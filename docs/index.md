---
hide:
  - toc
---

# TFOpt Documentation

<p>
  <img class="only-light" alt="TFOpt: TF effects on mRNA expression" src="assets/brand/wordmark-light.svg" width="460">
  <img class="only-dark" alt="TFOpt: TF effects on mRNA expression" src="assets/brand/wordmark-dark.svg" width="460">
</p>

TFOpt estimates the contributions of transcription factors (TFs) to time-resolved mRNA expression. For every target
mRNA it fits how much each of its TFs contributes (α), and for every TF how its protein series and its own phosphosite
series combine into its activity (β). This documentation covers the Python modules in this repository:

- `tfopt/`
- `processing/` (an alias of `tfopt.processing`)
- `config/`
- `config_loader.py`

TFOpt was originally developed by **Philomina Lillie Normann** and subsequently extended and refined by
**Abhinav Mishra**, with improvements to computational performance, code consistency, and software architecture.
TFOpt and [KinOpt](https://github.com/bibymaths/KinOpt) are architectural twins with distinct scientific
formulations; both come from [PhosKinTime](https://github.com/bibymaths/phoskintime). Cite TFOpt as
[doi:10.5281/zenodo.24690567](https://doi.org/10.5281/zenodo.24690567) (all versions). The metadata are in
[CITATION.cff](https://github.com/bibymaths/TFOpt/blob/main/CITATION.cff).

---

## Overview

TFOpt is organized around a TF-regulation optimization workflow:

1. Prepare and check the input tables with `tfopt.processing` (or `tfopt validate`).
2. Fit the TF weights (α) and the TF protein and phosphosite weights (β) with `tfopt.local` (`tfopt run`).
3. Review fitted outputs with `tfopt.fitanalysis` and the regulatory readout of `tfopt.analysis`.
4. Inspect feasibility and the KKT conditions with `tfopt.optimality`.
5. Load runtime settings from a `config.toml` through `config_loader.py` and `tfopt.api.load_config`.

The model, the constraints and the solver options are described in
[TF Optimization](Documentation/tfopt/README.md); the choice of each TF's base series and the time alignment in
[TF Base Series](Documentation/tfopt/tf_series.md).

---

## Package Areas

### `tfopt`

- `tfopt.api` is the library: `load_config`, `RunConfig`, `validate_inputs`, `run`, `read_results`. The command
  line and the GUI call it.
- `tfopt.local` runs the constrained optimization. The default method is SciPy SLSQP with the sum-to-one constraints
  and the bounds as exact constraints and analytic JAX gradients (`scipy-slsqp`), with 64 starts. The JAXopt methods
  are approximate options for this problem.
- `tfopt.fitanalysis` contains the post-fit figures and the workbook, regulatory, curve and network helpers.
- `tfopt.analysis` returns the regulatory readout and the curve similarity of a results folder as tables.
- `tfopt.optimality` checks feasibility and the KKT conditions of a fit.
- `tfopt.bundle` writes and checks the [run bundle](Documentation/bundle.md); `tfopt.examples` writes the synthetic
  example project; `tfopt.cli` is the `tfopt` command; `tfopt.app` is the GUI.

No evolutionary optimization is part of TFOpt.

### `processing`

`tfopt.processing` checks the input tables and maps TF → target edges; `processing` at the repository root is an alias
kept for scripts in a clone. See [Processing & Mapping](Documentation/processing/README.md).

### `config` and `config_loader.py`

`config.logconf` sets up logging; `config.cli` is a small command wrapper. `config_loader.py` finds and loads the
`config.toml` of a run (`--config`, `TFOPT_CONFIG`, else the clone's) and merges mode-specific overrides.

---

## Installing TFOpt

```bash
pip install tfopt       # or, in a clone: pixi install
pip install "tfopt[viz]"   # adds pydot and gravis for the diagrams and the network page
```

The diagrams also need Graphviz's `dot` program, which is a system package (`apt install graphviz`, `brew install graphviz`
or `conda install -c conda-forge graphviz`).

---

## Use cases

Each path below runs on the synthetic example that ships with TFOpt: `tfopt example <folder>` writes a study folder
(`data.xlsx`, `network/`, `tfopt.toml`) generated from a fixed seed (four TFs, four targets: a TF with a protein row and sites,
one with a protein row only, one with sites but no protein row, whose mRNA is used, and one with no series, which is
dropped). The targets are computed from known α and β, so a fit recovers them; the values are not biology. All three
are run by the test suite exactly as shown here.

### 1. The command line

```bash
--8<-- "examples/cli_example.sh"
```

The input is one folder; see [Inputs](Documentation/inputs.md). Separate files named by a `config.toml` work too
(`--config`). Both accept overrides on the command line. See the [Command line](Documentation/cli.md) page for every
subcommand and option.

### 2. As a library

```python
--8<-- "examples/library_example.py"
```

`api.run` writes the same outputs as the command line, including the run bundle; see the
[API Reference](reference.md) and the [Run bundle](Documentation/bundle.md) schema.

### 3. A complete script

[`run_tfopt.py`](examples/run_tfopt.py) (download) fits a study folder, or two CSV files and a network, writes the results,
the run bundle and the regulatory readout tables, and checks the bundle:

```python
--8<-- "examples/run_tfopt.py"
```

```bash
python run_tfopt.py                                          # the synthetic example
python run_tfopt.py my_study                                 # a study folder
python run_tfopt.py --input1 input1.csv --input3 input3.csv --network network --time-unit min \
    --value-type linear_fc --out results
```

With separate files the time unit and the kind of value must be declared: TFOpt assumes neither. See
[Inputs](Documentation/inputs.md).

### 4. The guided GUI

`tfopt-app` opens a step-by-step GUI in the browser (inputs, validation, configuration, run, results); see
[The TFOpt app](Documentation/app.md).

### 5. Tutorials

Jupyter notebooks, executed when this site is built: from the input format, the parameter layout and the objective
to a full run, its diagnostics and KKT conditions, and the library API with the run bundle; see
[Tutorials](tutorials/index.md).

See the [Configuration Reference](Documentation/configuration.md) for every setting.
