# TFOpt

TFOpt is independent. TFOpt and KinOpt are architectural twins with distinct scientific formulations. Preserve the TF protein/phosphosite model, alpha/beta meanings, the input contract and reporting contracts; do not rewrite them as kinase models.

Input contract: the study folder of PhosKinTime (its `docs/ecosystem/CONTRACTS.md`, sections 1 to 5), read by `tfopt/processing/study.py`: `data.xlsx`, `network/`, and optionally `ids_input.csv` with `ids.csv`, `mechanism.toml` and `tfopt.toml` (TFOpt's settings). TFOpt never writes into the user's study files, and the folder's `config.toml` is PhosKinTime's. The separate files (input1, input3 and a network folder, with declared units and value types) remain supported as the legacy route. The old schemas (positional `x1..xN` columns, `input4.csv`, undeclared units) are refused.

## Development

Use Pixi, Python 3.12 and float64. JAX evaluates the objective and its gradients. SciPy SLSQP (`scipy-slsqp`) is the approved optimisation driver for exact constraints, as in KinOpt; it is the only SciPy optimizer allowed (in `tfopt/local/opt/slsqp.py`), and finite-difference gradients are not allowed: the objective gradient comes from JAX and the linear constraints pass their exact Jacobian. The JAXopt methods remain available and are approximate for the production problem. Enable float64 before arrays are created. Evolutionary algorithms and other SciPy optimization backends are unsupported. Scientific behavior changes require regression tests. Preserve public function signatures and CLI flow. Cross-package imports from KinOpt/PhosKinTime or sibling repositories are prohibited unless explicitly justified.

Code lives in tfopt/local, tfopt/fitanalysis, tfopt/optimality, tfopt/processing (the top-level processing/ only re-exports it), config and config_loader.py. The command line (`tfopt`, `tfopt-local`), the GUI (`tfopt-app`) and the library API (`tfopt.api`) share one run path (`tfopt.api.run`); the analyses (`tfopt.analysis`, `tfopt.fitanalysis`) are read-only and must not alter the optimizer or production files. Documentation and notebooks follow KinOpt's structure, with TF-specific content. Keep existing numerical provenance and authorship comments. Use the existing isolated checkout; no worktrees unless requested.

Run `pixi run -e dev check-import`, `pixi run -e dev test`, `pixi run -e dev test-cov`, `pixi run -e docs docs-build`, and `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`. Keep generated output in ignored directories. Do not change the production configuration from notebooks. Do not claim convergence or feasibility without measuring both.

TFOpt was originally developed by **Philomina Lillie Normann** and subsequently extended and refined by **Abhinav Mishra**, with improvements to computational performance, code consistency, and software architecture.
