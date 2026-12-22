# API Reference

Generated from the docstrings of every module in the repository's Python packages. Each section lists a package and
all its submodules. The top-level `processing` package of a clone is an alias of `tfopt.processing` and is documented
there.

The public entry points:

| Task | Module |
|---|---|
| Load a configuration, check inputs, run, read results | `tfopt.api` (`load_study`, `load_config`, `RunConfig`, `validate_inputs`, `run`, `read_results`) |
| Write or check a run bundle | `tfopt.bundle` (`make_bundle`, `check_bundle`, `load_contract`) |
| Regulatory readout and curve similarity | `tfopt.analysis` (`network_readout`, `load_run`, `curve_similarity`) |
| Feasibility and KKT diagnostics | `tfopt.optimality.KKT`, `tfopt.optimality.kkt_diagnostics` |
| The model and the solvers | `tfopt.local.objfn.minfn`, `tfopt.local.opt.optrun`, `tfopt.local.opt.slsqp` |
| TF base series and time alignment | `tfopt.processing.tfseries` |
| The synthetic example | `tfopt.examples` (`write_example_study`, `write_example`, `example_inputs`, `example_tables`) |
| The command line and the GUI | `tfopt.cli`, `tfopt.local.__main__`, `tfopt.app` |

## tfopt

::: tfopt

## config

::: config

## config_loader

::: config_loader
