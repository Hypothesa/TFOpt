# Changelog

See [`release-notes/`](release-notes) for users and [`docs/CHANGELOG.md`](docs/CHANGELOG.md) for every commit.

## 0.4.0

- TFs without data (#26, KinOpt #22): conditional α (`Conditional`), unfitted β (`Status`), `tf_data_fallback = drop | error | drop_targets`, own-gene edges listed; bundle contract 1.2 (additive).
- Opt-in `baseline_share` (b + Σα = 1) and opt-in penalties `alpha_uniform_strength`, `beta_uniform_strength`, `derivative_strength`, none with a default strength. Default fits are unchanged.
- pandas 3 is supported (`pandas>=2.3.3,<4`); `fill_gaps` no longer fails on read-only arrays under pandas 3 (#28).
- Parallel starts no longer run the calling script again: the workers are started without it, so no `__main__` guard is needed (#29).
- `pip install "tfopt[viz]"` (pydot, gravis); clear messages for a missing package and for a missing Graphviz `dot`; the RNA-grid error names the times (#29).

## 0.3.3

- `tfopt.TFOpt`: one class over a study folder, with plain methods for the fit, its tables, figures, checks and files. It calls the existing functions; results are unchanged.
- A study layer can be read from a ptmcurve bundle (raw observations only), as PhosKinTime reads it.

## 0.3.2

- Fit a TF that has phosphosites but no protein and no mRNA from its sites; it was dropped with its edges. Results change for studies with such TFs.
- `fill_gaps` (`--fill-gaps`, off by default) fills a missing protein or phosphosite value between two measured times. Without it, a warning now says what a gap changes.

## 0.3.1

- Run bundles record paths relative to the study folder, not absolute ones; `config_sha256` is the same on every computer.

## 0.3.0

- Scale the penalty of losses 5 (the default) and 6 by the variance of the observed series (`loss_version` 2), so that the weights no longer depend on the size of the changes. Results of the default loss change slightly, more where the changes are small; `loss_type = 0` is unchanged.

## 0.2.0

- Add a read-only TFOpt Streamlit dashboard and shared scientific readout, Fréchet, visualization and diagram interfaces based on the pinned KinOpt reference.
- Add optional Pixi visualization dependencies/tasks and audit remaining standalone root/runtime references.
- Update maintained contributor attribution to Philomina Lillie Normann while retaining Abhinav Mishra and @Normann-BPh.

- Rank feasible multistart fits by objective before floating-point constraint residuals, including polishing comparisons.
- Require original-parameter stationarity for LBFGSB success and explicitly refine collapsed-stick solutions with ProjectedGradient.

- Extract TFOpt into an independent namespace and configuration workflow.
- Preserve the original transcription-factor model, seven losses and reporting pipeline.
- Replace local optimizer infrastructure with JAX float64/JAXopt and explicit feasibility diagnostics.
- Fix report prediction clipping to match fitting; fix padded-alpha allocation.
- Remove active evolutionary optimization; preserve original implementation in Git history.
- Add Pixi, scientific regression tests, documentation and ten TF-specific notebooks.
- Preserve attribution to Philomina Lillie Normann and Abhinav Mishra and both repository code owners.
