"""TFOpt as a library: load a configuration, check the inputs, run the fit, read the results (as kinopt.api).

The command line (``tfopt run``, ``tfopt-local``) and the GUI (``tfopt-app``) call these same functions::

    from tfopt import api
    config = api.load_config("config.toml", n_starts=8)        # or api.RunConfig(input1=..., input3=..., ...)
    report = api.validate(config)
    result = api.run(config)                                    # writes config.results_dir
    results = api.read_results(config.results_dir)

Nothing is read from config.toml at import, and ``run`` takes every path and setting from the ``RunConfig``.
TFOpt's model (DECISIONS_T6): target mRNA (input3) = Σ_TF α · (β0·X_TF + Σ_s β_s·S_TF,s), with X_TF the TF's input1
protein row (else its input3 mRNA), S_TF,s its own input1 sites, the TF→target edges from the network.

The inputs are declared, never guessed: ``time_unit`` and ``value_type`` have no default, every time column is named by
its time, and entities are UniProt accessions or names listed in ``ids`` (``tfopt.processing.prepare``). The fit reads
minutes, linear fold changes and canonical ids.
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import tomllib  # Python >= 3.12 (requires-python)

TF_PROTEIN_SOURCES = ('protein_then_mrna', 'mrna', 'legacy_first_site')
MS_ALIGNMENTS = ('by_time', 'legacy_position')
LOSS_TYPES = {0: 'MSE', 1: 'MAE', 2: 'soft L1', 3: 'Cauchy', 4: 'arctan', 5: 'elastic net', 6: 'Tikhonov'}

#: What the sign of each weight means. Negative weights are kept as fitted, in every start.
WEIGHT_SIGNS = {
    'alpha': 'alpha >= 0: the share of a TF in its target (sums to 1 per mRNA); it has no sign',
    'beta': 'beta may be negative: the component (the TF-level term or a phosphosite) lowers the TF activity; betas sum '
            'to 1 per TF. Kept as fitted; not a mode of regulation. The sign of a network edge is recorded with the '
            'edge (network_sign) and is not used by the fit'}

_PATH_FIELDS = ('input1', 'input3', 'input4', 'results_dir', 'copy_to_ode_data_dir', 'network', 'ids', 'study')


#: The settings of separate input files; a study folder replaces them all.
FILE_SETTINGS = ('input1', 'input3', 'network', 'ids', 'time_unit', 'value_type', 'baseline')


@dataclass
class RunConfig:
    """Every setting of a TFOpt run. Defaults are those of the shipped config.toml.

    The input is a study folder (``study``), or separate files (``input1``, ``input3``, ``network``, ``ids`` and their
    declarations), never both.

    Attributes:
        input1 (Path): TF protein and phosphosite series (``GeneID, Psite`` and one column per time, named by it;
            empty Psite = protein row).
        input3 (Path): mRNA series (``GeneID`` and the time columns): the targets, and the mRNA fallback of a TF.
        input4 (None): The legacy edge table; a run refuses it (``tfopt convert-input4`` makes a network of it).
        results_dir (Path): Output folder of the run.
        method (str): ``scipy-slsqp`` (exact constraints) or a JAXopt method (approximate for ill-conditioned fits).
        n_starts (int): Number of multistart starts.
        jitter_scale (float): Jitter of the starting values, as a fraction of each bound's span.
        start_seed (int): Seed of the starting values (α, β) drawn before the multistart.
        seed (int): First seed of the multistart; start i uses ``seed + i``.
        p_random (float): Probability that a start is drawn uniformly within the bounds instead of jittered.
        loss_type (int): 0 MSE, 1 MAE, 2 soft L1, 3 Cauchy, 4 arctan, 5 elastic net, 6 Tikhonov.
        lower_bound (float): Lower bound of β.
        upper_bound (float): Upper bound of β.
        prediction_transform (str): ``clip`` (default), ``none`` or ``softplus``; applied in the objective and in
            Estimated.
        tf_protein_source (str): ``protein_then_mrna`` (default), ``mrna`` or ``legacy_first_site`` (control only).
        ms_alignment (str): ``by_time`` (default) or ``legacy_position`` (control only).
        time_points (list[float] | None): RNA times in minutes. None: the times input3's columns name. If set, they
            must be those times (a check); TFOpt has no built-in time grid.
        ms_time_points (list[float] | None): MS times in minutes, as ``time_points`` for input1.
        out_file (str): Name of the results workbook.
        maxiter (int): Solver iteration cap.
        tol (float): Solver tolerance (SLSQP ftol).
        n_jobs (int): Parallel workers of the multistart (-1: all cores; 1: sequential in this process).
        threads_per_worker (int): XLA/OpenMP/BLAS threads of each worker.
        allow_nonsmooth (bool): Allow the quasi-Newton JAXopt methods on the nonsmooth losses 1 and 5.
        feasibility_tol (float): Constraint residual up to which a fit counts as feasible (success).
        acceptance_tol (float): Constraint residual up to which a start is accepted (with success and KKT).
        plots (bool): Draw the per-target, multistart and fit-analysis plots.
        fit_analysis (bool): Write the fit-analysis figures (``tfopt.fitanalysis``).
        report (bool): Group per-target files into folders and write ``report.html`` and the LaTeX tables.
        copy_to_ode_data_dir (Path | None): Also copy the workbook into this folder (never over an existing file).
        bundle (bool): Write the run bundle ``<results_dir>/<results_dir name>.tfopt.zip`` (see ``tfopt.bundle``).
        network (Path): Folder of a ptmweave network (``ptmweave-network/1``); its ``tf->gene`` edges are fitted.
            Required.
        ids (Path | None): Output of ``ptmweave map --key``, when ``GeneID`` holds names instead of accessions.
        time_unit (str | dict): Unit of the time columns: ``s``, ``min`` or ``h``; one for both files, or
            ``{"input1": ..., "input3": ...}``. Required.
        value_type (str | dict): ``linear_fc``, ``log2_fc``, ``intensity`` or ``log2_intensity``, likewise. Required.
        baseline (float | dict | None): Reference time of an intensity, in the file's time unit.
        study (Path | None): A PhosKinTime study folder (data.xlsx and network/; ``tfopt.processing.study``). The
            results go to ``<study>/results_tfopt`` unless ``results_dir`` is set.
        condition (str | None): The condition of the study to fit; required when its data have several.
        fill_gaps (bool): Fill a missing protein or phosphosite value between two measured times by interpolation (PCHIP)
            instead of leaving the series out. mRNA is never filled. Default False.
        tf_data_fallback (str): A TF without any series (``tfopt.processing.tfdata``): ``drop`` (default: only its
            edges; the targets keep their other TFs, whose α are flagged as conditional), ``error`` (the run stops)
            or ``drop_targets`` (every target that loses a TF is left out). KinOpt's ``kinase_data_fallback``.
        baseline_share (bool): Fit a baseline share b_i per target (``tfopt.local.optcon.baseline``): the part of
            its mRNA that does not change, with b_i + sum α = 1 and 0 <= b_i <= 1. The reported α sum to 1 over the
            TFs; b_i is Alpha Values "Baseline Share". Default False (no baseline, as before). KinOpt's
            ``baseline_share``.
        alpha_uniform_strength, beta_uniform_strength, derivative_strength (float | None): Optional penalties
            (``tfopt.local.objfn.penalties``), each off unless set to a number above 0, with no default strength:
            towards uniform α per target, towards uniform β per TF with several series, and on the difference of the
            observed and predicted slopes over time. Scaled by ``penalty_scale``, so a strength means the same
            whatever the size of the changes in the data. KinOpt's names. alpha_uniform_strength is refused with
            baseline_share.
    """

    input1: Path | None = None
    input3: Path | None = None
    input4: Path | None = None
    results_dir: Path | None = None
    time_points: list | None = None
    ms_time_points: list | None = None
    method: str = 'scipy-slsqp'
    n_starts: int = 64
    jitter_scale: float = 0.10
    start_seed: int = 0
    seed: int = 123
    p_random: float = 0.3
    loss_type: int = 5
    lower_bound: float = -4.0
    upper_bound: float = 4.0
    prediction_transform: str = 'clip'
    tf_protein_source: str = 'protein_then_mrna'
    ms_alignment: str = 'by_time'
    out_file: str = 'tfopt_results.xlsx'
    maxiter: int = 20000
    tol: float = 1e-10
    n_jobs: int = -1
    threads_per_worker: int = 1
    allow_nonsmooth: bool = False
    feasibility_tol: float = 1e-8
    acceptance_tol: float = 1e-10
    plots: bool = True
    fit_analysis: bool = True
    report: bool = True
    copy_to_ode_data_dir: Path | None = None
    bundle: bool = True
    network: Path | None = None
    ids: Path | None = None
    time_unit: str | dict | None = None
    value_type: str | dict | None = None
    baseline: float | dict | None = None
    study: Path | None = None
    condition: str | None = None
    fill_gaps: bool = False
    tf_data_fallback: str = 'drop'
    baseline_share: bool = False
    alpha_uniform_strength: float | None = None
    beta_uniform_strength: float | None = None
    derivative_strength: float | None = None

    def __post_init__(self):
        from tfopt.local.objfn.minfn import PREDICTION_TRANSFORMS
        from tfopt.processing.prepare import INPUT4_MESSAGE, declarations
        from tfopt.local.opt.optrun import METHODS
        for name in _PATH_FIELDS:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, Path(value))
        if self.input4 is not None:
            raise ValueError(INPUT4_MESSAGE)
        if self.study is not None:
            also = [n for n in FILE_SETTINGS if getattr(self, n) is not None]
            if also:
                raise ValueError(f"a study folder holds every input; do not also set {', '.join(also)}")
            if self.results_dir is None:  # PhosKinTime leaves results* out of the study's files
                self.results_dir = (self.study.parent if self.study.is_file() else self.study) / 'results_tfopt'
        else:
            if self.condition is not None:
                raise ValueError('condition selects the condition of a study folder; set study')
            for name, what in (('input1', 'a study folder in study, or the separate files'), ('input3', 'the mRNA series'),
                               ('results_dir', 'the output folder'), ('network', 'a ptmweave network folder')):
                if getattr(self, name) is None:
                    raise ValueError(f'{name} ({what}) must be set')
            declarations(self.time_unit, self.value_type, self.baseline)  # both required: nothing is assumed
        if self.method not in METHODS:
            raise ValueError(f"method {self.method!r} is not supported; choose from {', '.join(METHODS)}")
        if self.prediction_transform not in PREDICTION_TRANSFORMS:
            raise ValueError(f"prediction_transform {self.prediction_transform!r} is not supported; choose from "
                             f"{', '.join(PREDICTION_TRANSFORMS)}")
        if self.tf_protein_source not in TF_PROTEIN_SOURCES:
            raise ValueError(f"tf_protein_source {self.tf_protein_source!r} is not supported; choose from "
                             f"{', '.join(TF_PROTEIN_SOURCES)}")
        if self.ms_alignment not in MS_ALIGNMENTS:
            raise ValueError(f"ms_alignment {self.ms_alignment!r} is not supported; choose from {', '.join(MS_ALIGNMENTS)}")
        if int(self.loss_type) not in LOSS_TYPES:
            raise ValueError(f"loss_type {self.loss_type!r} is not supported; choose from 0..6")
        if not isinstance(self.fill_gaps, bool):
            raise ValueError(f'fill_gaps must be true or false, got {self.fill_gaps!r}')
        from tfopt.processing.tfdata import check_fallback
        check_fallback(self.tf_data_fallback)
        if not isinstance(self.baseline_share, bool):
            raise ValueError(f'baseline_share must be true or false, got {self.baseline_share!r}')
        from tfopt.local.objfn.penalties import PENALTY_SETTINGS, check_strength
        for name in PENALTY_SETTINGS:
            setattr(self, name, check_strength(name, getattr(self, name)))
        if self.baseline_share and self.alpha_uniform_strength is not None:
            raise ValueError('alpha_uniform_strength is not available with baseline_share: the uniform shares would '
                             'include the baseline; set one of them')
        if int(self.n_starts) < 1:
            raise ValueError('n_starts must be at least 1')
        if not float(self.lower_bound) <= float(self.upper_bound):
            raise ValueError('lower_bound must not exceed upper_bound')
        self.loss_type = int(self.loss_type)
        self.n_starts = int(self.n_starts)
        for name in ('time_points', 'ms_time_points'):
            value = getattr(self, name)
            setattr(self, name, None if value is None or len(value) == 0 else [float(t) for t in value])

    @property
    def workbook(self) -> Path:
        """Path of the results workbook."""
        return self.results_dir / self.out_file

    def to_dict(self) -> dict:
        """Return the configuration as JSON-serializable values (paths as strings)."""
        out = dataclasses.asdict(self)
        for name in _PATH_FIELDS:
            out[name] = None if out[name] is None else str(out[name])
        return out

    def replace(self, **overrides) -> 'RunConfig':
        """Return a copy with some settings changed (unknown names raise TypeError)."""
        return dataclasses.replace(self, **overrides)


#: Values a config.toml gets for keys it does not set: the settings in effect before those keys existed (the
#: tfopt-local defaults), as KinOpt keeps 10/0.20 for absent n_starts/jitter_scale. The shipped config.toml sets
#: every key to the RunConfig defaults.
LEGACY_DEFAULTS = {'method': 'lbfgsb', 'n_starts': 4, 'jitter_scale': 0.05, 'seed': 0, 'maxiter': 1000, 'tol': 1e-7,
                   'n_jobs': 1}


def load_config(path=None, **overrides) -> RunConfig:
    """Read a RunConfig from a config.toml (``[paths]``, ``[tfopt]`` and ``[tfopt.modes.local]``).

    Relative paths in ``[paths]`` are resolved against the folder of the config file. Keys the file does not set
    get `LEGACY_DEFAULTS` (the earlier tfopt-local behaviour), then the `RunConfig` defaults. ``jitter_frac`` is
    accepted for ``jitter_scale``.

    ``[tfopt] study = "<folder>"`` names a study folder in place of the input keys; what the file does not set then has
    the `RunConfig` default. A config.toml with a ``[study]`` table and no input for TFOpt is PhosKinTime's, of a study
    folder: that folder is read by `load_study`.

    Args:
        path (str | Path | None): The config.toml. If None, the one ``config_loader`` finds (``--conf``,
            ``TFOPT_CONFIG``, else the clone's config.toml).
        **overrides: Settings to change, by `RunConfig` field name.

    Returns:
        RunConfig: The resolved configuration.

    Raises:
        TypeError: An override is not a `RunConfig` field.
        ValueError: A setting has an unsupported value, or both jitter_scale and jitter_frac are set.
    """
    if path is None:
        import config_loader
        path = config_loader.config_path()
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text())
    root = path.parent
    paths = raw.get('paths', {}) or {}
    tf = dict(raw.get('tfopt', {}) or {})
    tf.update((tf.pop('modes', {}) or {}).get('local', {}) or {})
    if 'jitter_frac' in tf:  # the earlier name
        if 'jitter_scale' in tf and tf['jitter_scale'] != tf['jitter_frac']:
            raise ValueError('Set either jitter_scale or jitter_frac, not both')
        tf['jitter_scale'] = tf.pop('jitter_frac')
    unknown = set(overrides) - {f.name for f in dataclasses.fields(RunConfig)}
    if unknown:
        raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
    files_given = [k for k in FILE_SETTINGS if tf.get(k) is not None]
    study = overrides.get('study')
    if study is None and not any(overrides.get(k) is not None for k in FILE_SETTINGS):
        if tf.get('study'):
            study = root / tf['study']
        elif isinstance(raw.get('study'), dict) and not files_given:  # PhosKinTime's config.toml of a study folder
            return load_study(root, **overrides)
        if study is not None and files_given:
            raise ValueError(f"{path}: [tfopt] sets study and {', '.join(files_given)}; a study folder holds every input")
    if study is not None:
        skip = {*FILE_SETTINGS, 'study', 'results_dir', 'copy_to_ode_data_dir', 'input4'}
        values = {f.name: tf[f.name] for f in dataclasses.fields(RunConfig) if f.name in tf and f.name not in skip}
        if paths.get('results_dir'):
            values['results_dir'] = root / paths['results_dir']
        if tf.get('copy_to_ode_data_dir'):
            values['copy_to_ode_data_dir'] = root / paths.get('ode_data_dir', 'data/ode')
        return RunConfig(**{**values, **overrides, 'study': study})
    data_dir = root / paths.get('data_dir', 'data')
    values = {
        'input1': data_dir / tf.get('input1', 'input1.csv'),
        'input3': data_dir / tf.get('input3', 'input3.csv'),
        'results_dir': root / paths.get('results_dir', 'results'),
    }
    if tf.get('input4') and 'input4' not in overrides:
        from tfopt.processing.prepare import INPUT4_MESSAGE
        raise ValueError(f'{path}: {INPUT4_MESSAGE}')
    for key in ('network', 'ids'):
        if tf.get(key):
            values[key] = data_dir / tf.pop(key)
    simple = {f.name for f in dataclasses.fields(RunConfig)} - set(values) - {'copy_to_ode_data_dir', 'input4'}
    for key in simple:
        if key in tf:
            values[key] = tf[key]
    if tf.get('copy_to_ode_data_dir'):
        values['copy_to_ode_data_dir'] = root / paths.get('ode_data_dir', 'data/ode')
    missing = [k for k in ('network', 'time_unit', 'value_type') if k not in values and k not in overrides]
    if missing:
        raise ValueError(f"{path}: [tfopt] must set {', '.join(missing)}; TFOpt assumes no network, time unit or kind of "
                         'value')
    for key, value in LEGACY_DEFAULTS.items():
        values.setdefault(key, value)
    values.update(overrides)
    return RunConfig(**values)


# ----------------------------------------------------------------------------------------------- validation

@dataclass
class ValidationReport:
    """Result of `validate_inputs`.

    Attributes:
        checks (DataFrame): One row per check: 'check', 'status' (``ok``, ``warning``, ``error``), 'count',
            'detail'.
        coverage (dict): Counts: targets, targets_used, tfs, tfs_protein, tfs_mrna, tfs_first_site,
            tfs_sites (fitted from their phosphosites alone), tfs_excluded, edges, edges_used, input1_rows, input3_rows, input4_rows.
        skipped (DataFrame): Edges and targets a run would drop (``Source``, ``Target``, ``reason``).
    """

    checks: pd.DataFrame
    coverage: dict
    skipped: pd.DataFrame

    @property
    def errors(self) -> pd.DataFrame:
        """The checks with status ``error``."""
        return self.checks[self.checks['status'] == 'error']

    @property
    def ok(self) -> bool:
        """True if no check failed with an error."""
        return self.errors.empty


def load_study(folder, **overrides) -> RunConfig:
    """The RunConfig of a study folder: the settings of its ``tfopt.toml``, if it has one, then the `RunConfig` defaults.

    ``tfopt.toml`` has the ``[tfopt]`` table of a TFOpt config.toml, without inputs and paths: the folder decides those.
    The folder's config.toml is PhosKinTime's and holds no TFOpt settings.

    Args:
        folder (str | Path): The study folder.
        **overrides: Settings to change, by `RunConfig` field name (``condition``, ``n_starts``, ...).

    Raises:
        TypeError: An override is not a `RunConfig` field.
        ValueError: The folder does not exist, tfopt.toml sets an input or a path, config.toml has a ``[tfopt]`` table,
            or a setting has an unsupported value.
    """
    from tfopt.processing.study import CONFIG, SETTINGS, study_root
    root = study_root(folder)
    config, settings = root / CONFIG, root / SETTINGS
    if config.is_file() and 'tfopt' in tomllib.loads(config.read_text(encoding='utf-8')):
        raise ValueError(f"{config} has a [tfopt] table; it is PhosKinTime's file. Put TFOpt's settings into {settings}")
    if settings.is_file():
        raw = tomllib.loads(settings.read_text(encoding='utf-8'))
        tf = {**(raw.get('tfopt') or {}), **(((raw.get('tfopt') or {}).get('modes') or {}).get('local') or {})}
        bad = sorted(set(raw) - {'tfopt'}) + sorted(set(tf) & {*FILE_SETTINGS, 'input4', 'study', 'results_dir'})
        if bad:
            raise ValueError(f"{settings}: {', '.join(bad)} cannot be set here; it holds the settings in a [tfopt] table, "
                             "and the study folder decides the inputs and paths")
        return load_config(settings, **{**overrides, 'study': root})
    return RunConfig(**{**overrides, 'study': root})


class InputError(ValueError):
    """The input files cannot be read as declared (``validate`` reports the same without raising)."""


def validate(config: RunConfig) -> ValidationReport:
    """`validate_inputs` with the inputs and declarations of a RunConfig."""
    c = config
    if c.study is not None:
        return _validate(lambda: _prepare(c), c.ms_time_points, c.time_points, c.tf_protein_source, c.ms_alignment,
                         c.tf_data_fallback)
    return validate_inputs(c.input1, c.input3, network=c.network, ids=c.ids, time_unit=c.time_unit,
                           value_type=c.value_type, baseline=c.baseline, ms_time_points=c.ms_time_points,
                           time_points=c.time_points, tf_protein_source=c.tf_protein_source,
                           ms_alignment=c.ms_alignment, fill_gaps=c.fill_gaps, tf_data_fallback=c.tf_data_fallback)


def _prepare(c):
    """The model's tables of a configuration, from its study folder or its separate files."""
    if c.study is not None:
        from tfopt.processing.study import prepare_study
        return prepare_study(c.study, c.condition, c.fill_gaps)
    from tfopt.processing.prepare import prepare_inputs
    return prepare_inputs(c.input1, c.input3, c.network, ids=c.ids, time_unit=c.time_unit, value_type=c.value_type,
                          baseline=c.baseline, fill_gaps=c.fill_gaps)


def _grid_errors(prepared, ms_time_points, time_points) -> list:
    """How the configured grids (None: not configured) differ from the times the files name."""
    errors = []
    for name, grid, times in (('input1', ms_time_points, prepared.ms_time_points),
                              ('input3', time_points, prepared.time_points)):
        if grid is not None and not (len(grid) == len(times) and np.allclose(grid, times, rtol=1e-9, atol=1e-12)):
            errors.append(f'{name} has the times {times} (min), the configuration {list(grid)}')
    return errors


def validate_inputs(input1, input3, input4=None, *, ms_time_points=None, time_points=None,
                    tf_protein_source='protein_then_mrna', ms_alignment='by_time', network=None, ids=None,
                    time_unit=None, value_type=None, baseline=None, fill_gaps=False,
                    tf_data_fallback='drop') -> ValidationReport:
    """Check the inputs before a run: declarations, headers, ids, values, duplicates, coverage and what a run drops.

    The inputs are prepared as a run prepares them (``tfopt.processing.prepare``); a missing declaration, a positional
    header or an unusable network is the error ``inputs``. The other checks mirror what ``tfopt.local`` requires:
    numeric, finite time series; unique (GeneID, Psite) rows in input1. Entities without a canonical id are listed
    (warning ``entities without an id``, and in ``skipped``). A TF without
    any series (no input1 row and no input3 mRNA) is dropped with its edges (warning); the check ``gaps in TF series``
    says what a missing value means for a TF; a target without
    an input3 row, or without a regulator with a series, is dropped (warning).

    Args:
        input1, input3 (str | Path | DataFrame): The data files.
        input4: The legacy edge table: refused, with the command that converts it.
        ms_time_points, time_points (list[float] | None): Configured times in minutes, checked against the files.
        tf_protein_source, ms_alignment (str): As the run settings.
        network, ids, time_unit, value_type, baseline, fill_gaps: As the run settings.
        tf_data_fallback (str): As the run setting; ``error`` makes a TF without data an error, the others a warning.

    Returns:
        ValidationReport: Checks, coverage and what a run would skip.
    """
    from tfopt.processing.prepare import INPUT4_MESSAGE, prepare_inputs

    def prepare():
        if input4 is not None:
            raise ValueError(INPUT4_MESSAGE)
        return prepare_inputs(input1, input3, network, ids=ids, time_unit=time_unit, value_type=value_type,
                              baseline=baseline, fill_gaps=fill_gaps)
    return _validate(prepare, ms_time_points, time_points, tf_protein_source, ms_alignment, tf_data_fallback)


def _validate(prepare, ms_time_points, time_points, tf_protein_source, ms_alignment,
              tf_data_fallback='drop') -> ValidationReport:
    """The checks of `validate_inputs` on the tables ``prepare()`` returns."""
    rows = []

    def add(check, status, count=0, detail=''):
        rows.append({'check': check, 'status': status, 'count': int(count), 'detail': detail})

    coverage = {'input1_rows': 0, 'input3_rows': 0, 'input4_rows': 0, 'targets': 0, 'targets_used': 0, 'tfs': 0,
                'tfs_protein': 0, 'tfs_mrna': 0, 'tfs_first_site': 0, 'tfs_sites': 0, 'tfs_excluded': 0,
                'edges': 0, 'edges_used': 0}
    skipped = pd.DataFrame(columns=['Source', 'Target', 'reason'])
    try:
        prepared = prepare()
    except (ValueError, OSError) as exc:
        add('inputs', 'error', 1, str(exc))
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)
    add('inputs', 'ok')
    left_out = prepared.unresolved
    add('entities without an id', 'warning' if len(left_out) else 'ok', len(left_out),
        '; '.join(f'{r.table} {r.input}: {r.reason}' for r in left_out.head(10).itertuples()))
    not_used = prepared.network['edges_left_out']
    add('network edges not used', 'ok', sum(not_used.values()), ', '.join(f'{k} {n}' for k, n in not_used.items()))
    d1, d3, d4 = prepared.input1, prepared.input3, prepared.input4
    ms, rna = prepared.ms_time_points, prepared.time_points
    cols1 = [c for c in d1.columns if c not in ('GeneID', 'Psite')]
    cols3 = [c for c in d3.columns if c != 'GeneID']
    grid_errors = _grid_errors(prepared, ms_time_points, time_points)
    add('time grids', 'error' if grid_errors else 'ok', len(grid_errors), '; '.join(grid_errors))
    if grid_errors:
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)

    coverage.update(input1_rows=len(d1), input3_rows=len(d3), input4_rows=len(d4))
    for name, frame, cols, ids in (('input1', d1, cols1, ['GeneID', 'Psite']), ('input3', d3, cols3, ['GeneID'])):
        values = frame[cols].apply(pd.to_numeric, errors='coerce')
        bad = ~np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
        label = frame[ids].astype(str).agg(' '.join, axis=1)
        add(f'{name} time series values', 'error' if bad.any() else 'ok', bad.sum(),
            f"rows with missing or non-numeric values: {', '.join(label[bad].head(10))}" if bad.any() else '')
    d1['Psite'] = d1['Psite'].fillna('').astype(str).str.strip()
    dup1 = d1.duplicated(['GeneID', 'Psite'], keep=False)
    add('duplicated input1 row', 'error' if dup1.any() else 'ok', dup1.sum(),
        ', '.join((d1.loc[dup1, 'GeneID'] + ' ' + d1.loc[dup1, 'Psite']).drop_duplicates().head(10)))
    dup3 = d3['GeneID'].duplicated(keep=False)
    add('duplicated input3 row', 'warning' if dup3.any() else 'ok', dup3.sum(),
        'the first row of each GeneID is used' if dup3.any() else '')
    if any(r['status'] == 'error' for r in rows):
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)

    from tfopt.processing.map import regulation_map
    from tfopt.processing.tfseries import build_tf_series, gap_notes, source_counts
    series = build_tf_series(d1, d3.drop_duplicates('GeneID'), source=tf_protein_source, ms_time_points=ms,
                             rna_time_points=rna, alignment=ms_alignment)
    reg = regulation_map(d4)
    targets_rna = set(d3['GeneID'].astype(str).str.strip())
    edges = [(tf, gene) for gene, tfs in reg.items() for tf in tfs]
    from tfopt.processing.tfdata import error_message, own_gene_note, tf_data_record
    record = tf_data_record(reg, series.sources, series.excluded, targets_rna, tf_data_fallback)
    left_out_targets = set(record['targets_dropped'])
    drop = []
    for tf, gene in edges:
        if gene not in targets_rna:
            drop.append((tf, gene, 'target has no input3 row'))
        elif tf not in series.sources:
            drop.append((tf, gene, f"TF has {series.excluded.get(tf, 'no input1 or input3 series')}"))
        elif gene in left_out_targets:
            drop.append((tf, gene, 'target lost a TF without data (tf_data_fallback = drop_targets)'))
    dropped_edges = {(tf, g) for tf, g, _ in drop}
    used_edges = [(tf, g) for tf, g in edges if (tf, g) not in dropped_edges]
    targets = sorted({g for _, g in edges})
    targets_used = sorted({g for _, g in used_edges})
    for g in sorted(set(targets) - set(targets_used)):
        if g in targets_rna and g not in left_out_targets:
            drop.append(('', g, 'target has no regulator with a series'))
    used_tfs = sorted({tf for tf, _ in used_edges})
    kinds = source_counts(series.sources[tf] for tf in used_tfs)
    coverage.update(targets=len(targets), targets_used=len(targets_used), tfs=len({tf for tf, _ in edges}),
                    tfs_protein=kinds['protein'], tfs_mrna=kinds['mrna'],
                    tfs_first_site=kinds['first_site'], tfs_sites=kinds['site'],
                    tfs_excluded=len({tf for tf, _ in edges} - set(used_tfs)), edges=len(edges),
                    edges_used=len(used_edges))
    notes = gap_notes(prepared, series.sources, tf_protein_source)
    add('gaps in TF series', 'warning' if notes else 'ok', len(notes), '; '.join(notes[:10]))
    n_tf_drop = sum(1 for _, _, r in drop if r.startswith('TF '))
    if tf_data_fallback == 'error' and record['tfs_without_data']:
        add('TF without series', 'error', coverage['tfs_excluded'], error_message(record))
    else:
        add('TF without series', 'warning' if n_tf_drop else 'ok', coverage['tfs_excluded'],
            f'{n_tf_drop} edges dropped' if n_tf_drop else '')
    n_cond = len(record['conditional_targets'])
    add('targets that lost a TF', 'warning' if n_cond or record['targets_dropped'] else 'ok',
        n_cond + len(record['targets_dropped']),
        (f"conditional alpha: {', '.join(t['target_id'] for t in record['conditional_targets'][:10])}" if n_cond else
         f"left out (tf_data_fallback = drop_targets): {', '.join(record['targets_dropped'][:10])}"
         if record['targets_dropped'] else ''))
    own = record['own_gene_edges']
    add('TFs regulating their own gene', 'warning' if own else 'ok', len(own),
        '; '.join(own_gene_note(e) for e in own[:10]))
    n_target_drop = sum(1 for _, _, r in drop if r.startswith('target'))
    add('target dropped', 'warning' if n_target_drop else 'ok', n_target_drop,
        ', '.join(sorted({g for _, g, r in drop if r.startswith('target')})[:10]))
    add('targets to fit', 'error' if not targets_used else 'ok', len(targets_used),
        '' if targets_used else 'no target has a regulator with a series')
    add('coverage', 'ok', coverage['targets_used'],
        f"{coverage['targets_used']} targets, {len(used_tfs)} TFs ({coverage['tfs_protein']} protein, "
        f"{coverage['tfs_mrna']} mRNA, {coverage['tfs_first_site']} first site, {coverage['tfs_sites']} sites only), "
        f"{coverage['edges_used']} of "
        f"{coverage['edges']} edges")
    skipped = pd.DataFrame(drop, columns=['Source', 'Target', 'reason'])
    return ValidationReport(pd.DataFrame(rows), coverage, skipped)


# ------------------------------------------------------------------------------------------------------ run

@dataclass
class RunResult:
    """Result of `run`.

    Attributes:
        config (RunConfig): The configuration used.
        results_dir (Path): Output folder.
        workbook (Path): Results workbook.
        best_objective (float): Objective of the selected fit.
        selected_start (int): Start id of the selected fit.
        success (bool): The selected fit converged and is feasible.
        accepted (bool): Success, constraint residual <= 1e-10 and the KKT verdict.
        multistart (DataFrame): One row per start (multistart_summary.csv).
        kkt: KKT diagnostics of the selected fit (``tfopt.optimality.kkt_diagnostics.KKTReport``).
        diagnostics (dict): The contents of diagnostics.json.
        bundle (Path | None): The run bundle (zip), if written.
    """

    config: RunConfig
    results_dir: Path
    workbook: Path
    best_objective: float
    selected_start: int
    success: bool
    accepted: bool
    multistart: pd.DataFrame
    kkt: object
    diagnostics: dict
    bundle: Path | None = None


def _git_info():
    """Commit, branch and dirty flag of the code, if it runs from a git clone (else None values)."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    try:
        def git(*a):
            return subprocess.run(['git', *a], cwd=root, capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        if git('rev-parse', '--show-toplevel') != str(root):
            raise RuntimeError
        return {'commit': git('rev-parse', 'HEAD'), 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
                'dirty': bool(git('status', '--porcelain', '--untracked-files=no'))}
    except Exception:
        return {'commit': None, 'branch': None, 'dirty': None}


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _baseline_record(gene_ids, shares):
    """run_config.json's ``baseline_share``: what b means, and the targets whose TFs explain almost nothing."""
    from tfopt.local.optcon.baseline import HIGH_BASELINE, MEANING, high_targets
    high = high_targets(gene_ids, shares)
    if high:
        logger.warning(f"{len(high)} target(s) with a baseline share above {HIGH_BASELINE}: their TFs explain almost "
                       f"nothing of them: {', '.join(map(str, high[:10]))}")
    return {'enabled': True, 'meaning': MEANING, 'high_above': HIGH_BASELINE, 'targets_high': [str(g) for g in high],
            'shares': {str(g): float(b) for g, b in zip(gene_ids, shares)}}


def run(config: RunConfig, progress=None, quiet=False) -> RunResult:
    """Run the fit with a RunConfig and write the results to ``config.results_dir``.

    The inputs are first converted to the form the model reads (minutes, linear fold changes, canonical ids) and
    written to ``<results_dir>/inputs``; the rows left out are listed in ``unresolved_entities.csv``.

    Writes the same outputs as ``tfopt-local``: the workbook (Alpha Values, Beta Values with Source, Residuals,
    Observed, Estimated, Optimization Results, KKT Diagnostics, KKT Multipliers), multistart_summary.csv,
    multistart_params.npz, diagnostics.json and, if enabled, the plots, fit-analysis figures, LaTeX tables and
    report.html; plus ``run_config.json`` (resolved configuration, seeds, versions, git commit, input sha256s,
    selected start, KKT verdict) and the log in ``<results_dir>/logs``.

    Args:
        config (RunConfig): The run settings.
        progress (callable | None): Called as ``progress(done, total, result)`` each time a start finishes.
        quiet (bool): Show only warnings and errors on the console; the log file is complete either way.

    Returns:
        RunResult: Summary of the run (also when the selected fit is not accepted; check ``accepted``).
    """
    import logging
    from tfopt import __version__
    from tfopt.local.config.logconf import setup_logger
    from tfopt.local.exporter.plotout import plot_estimated_vs_observed, plot_multistart_summary_runtime_overlay
    from tfopt.local.exporter.sheetutils import (export_multistart_results, export_to_ode_data_dir,
                                                 save_multistart_solutions_npz, save_results_to_excel, workbook_order)
    from tfopt.local.objfn.minfn import LOSS_VERSION, compute_predictions, objective_, penalty_scale
    from tfopt.local.opt.optrun import multistart_config, run_optimizer, run_optimizer_multistart, \
        _get_constraint_violation
    from tfopt.local.optcon.feasibility import ParameterGeometry
    from tfopt.local.optcon.filter import load_and_filter_data, prepare_data
    from tfopt.local.utils.iodata import create_report
    from tfopt.local.utils.params import get_optimization_parameters, postprocess_results
    from tfopt.optimality.KKT import diagnostics as optimality_diagnostics
    from tfopt.optimality.kkt_diagnostics import kkt_report, summary_columns
    from tfopt.fitanalysis.metrics import fit_metrics

    c = config
    out_dir = Path(c.results_dir)
    log_dir = out_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_dir=log_dir)
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            handler.setLevel(logging.WARNING if quiet else logging.INFO)
    logger.info('[Local Optimization] mRNA-TF Optimization Problem Started')
    from tfopt.processing.ids import STATUSES
    from tfopt.processing.tfseries import base_row, gap_notes, source_counts
    try:
        prepared = _prepare(c)
    except (ValueError, OSError) as exc:
        raise InputError(str(exc)) from exc
    grid_errors = _grid_errors(prepared, c.ms_time_points, c.time_points)
    if grid_errors:
        raise InputError('; '.join(grid_errors))
    c = c.replace(ms_time_points=prepared.ms_time_points, time_points=prepared.time_points)
    model_inputs = prepared.write(out_dir / 'inputs')
    prepared.unresolved.to_csv(out_dir / 'unresolved_entities.csv', index=False)
    for r in prepared.unresolved.itertuples():
        logger.warning(f'{r.table} {r.input} left out: {r.status} ({r.reason})')
    net = prepared.network
    logger.info(f"[Network] {net['edges_used']} TF -> gene edges used; not used: {net['edges_left_out'] or 'none'}; "
                f"licences: {', '.join(net['licences'].get('licences', []))}")
    workbook = out_dir / c.out_file
    transform, loss_type = c.prediction_transform, c.loss_type

    try:
        (gene_ids, expr_matrix, expr_time_cols, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols,
         reg_map, tf_sources, tf_data) = load_and_filter_data(
            **model_inputs, source=c.tf_protein_source, alignment=c.ms_alignment,
            ms_time_points=c.ms_time_points, rna_time_points=c.time_points, with_sources=True,
            tf_data_fallback=c.tf_data_fallback, with_tf_data=True)
    except ValueError as exc:
        if (c.tf_data_fallback == 'error' and 'tf_data_fallback' in str(exc)) \
                or 'No genes with regulators' in str(exc):  # e.g. drop_targets left no target
            raise InputError(str(exc) + ('' if c.tf_data_fallback != 'drop_targets' else
                                         ' (tf_data_fallback = drop_targets left out every target that lost a TF)')) \
                from exc
        raise
    from tfopt.processing.tfdata import beta_status, own_gene_note
    for entry in (*tf_data['tfs_with_data'], *tf_data['tfs_without_data']):
        entry['gene'] = prepared.genes.get(entry['tf'])
    if tf_data['conditional_targets']:
        logger.warning(f"{len(tf_data['conditional_targets'])} target(s) lost a TF without data; their alpha are "
                       f"conditional: {', '.join(t['target_id'] for t in tf_data['conditional_targets'][:10])}")
    for edge in tf_data['own_gene_edges']:
        logger.warning(own_gene_note(edge))
    for note in gap_notes(prepared, tf_sources, c.tf_protein_source):
        logger.warning(f'Gap in a TF series: {note}')
    # The TFs, edges and sources of the results: with baseline_share the fit has one more TF, a constant series
    report_tf_ids, report_reg_map, report_sources = tf_ids, reg_map, tf_sources
    if c.baseline_share:
        from tfopt.local.optcon.baseline import add_baseline
        report_reg_map, report_sources = {g: list(t) for g, t in reg_map.items()}, dict(tf_sources)
        try:
            tf_ids = add_baseline(tf_ids, tf_protein, tf_psite_data, tf_psite_labels, reg_map, tf_sources, gene_ids,
                                  len(tf_time_cols))
        except ValueError as exc:
            raise InputError(str(exc)) from exc
    fixed_arrays, T_use = prepare_data(gene_ids, expr_matrix, tf_ids, tf_protein, tf_psite_data, tf_psite_labels,
                                       tf_time_cols, reg_map)
    (expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, _, psite_labels_arr,
     num_psites) = fixed_arrays
    x0, n_alpha, beta_start_indices, bounds, _, n_genes, _, num_psites, lin_cons, T_use = \
        get_optimization_parameters(expression_matrix, tf_protein_matrix, n_reg, T_use, psite_labels_arr,
                                    num_psites, c.lower_bound, c.upper_bound, regulators=regulators,
                                    seed=c.start_seed)
    from tfopt.local.objfn.penalties import SUMMARY_LABELS, build_penalties, strengths_record
    strengths = strengths_record(c.alpha_uniform_strength, c.beta_uniform_strength, c.derivative_strength)
    try:
        penalties = build_penalties(*strengths.values(), expression_matrix=expression_matrix,
                                    time_points=c.time_points, regulators=regulators, n_reg=n_reg, n_genes=n_genes,
                                    beta_start_indices=beta_start_indices, num_psites=num_psites, T_use=T_use)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    if penalties is not None:
        logger.info('[Penalties] ' + ', '.join(f'{k} = {v}' for k, v in strengths.items() if v is not None)
                    + f'; scale {penalties.scale:.6g}')
        if penalties.beta_strength is not None and penalties.n_tfs == 0:
            logger.warning('beta_uniform_strength: no TF has several series, so the penalty is 0')
    cfg = multistart_config({'method': c.method, 'n_starts': c.n_starts, 'jitter_frac': c.jitter_scale,
                             'seed': c.seed, 'p_random': c.p_random, 'maxiter': c.maxiter, 'tol': c.tol,
                             'n_jobs': c.n_jobs, 'threads_per_worker': c.threads_per_worker,
                             'allow_nonsmooth': c.allow_nonsmooth, 'feasibility_tol': c.feasibility_tol,
                             'acceptance_tol': c.acceptance_tol},
                            prediction_transform=transform, penalties=penalties)
    logger.info(f'[Multistart] method={cfg.method} n_starts={cfg.n_starts} jitter={cfg.jitter_frac} '
                f'seed={cfg.seed} start_seed={c.start_seed} n_jobs={cfg.n_jobs} '
                f'threads_per_worker={cfg.threads_per_worker}')
    result, all_results = run_optimizer_multistart(
        x0, bounds, lin_cons, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use,
        n_genes, beta_start_indices, num_psites, loss_type, run_optimizer_func=run_optimizer, cfg=cfg, polish=True,
        progress=progress)
    logger.info(f"[Multistart] best fun={result.fun} success={result.success} "
                f"cv={_get_constraint_violation(result)} start_id={getattr(result, 'start_id', None)}")
    summary = export_multistart_results(all_results)
    summary.to_csv(out_dir / 'multistart_summary.csv', index=False)
    fit_x = result.x
    report_layout, shares, stored, start_shares = (regulators, n_reg, beta_start_indices, num_psites), None, \
        all_results, None
    if c.baseline_share:  # the results hold the TFs' α (summing to 1) and b; the fit's vector is in the KKT sheets
        from types import SimpleNamespace
        from tfopt.local.optcon.baseline import Split
        split = Split(regulators, n_reg, beta_start_indices, num_psites)
        report_layout = split.reported_layout(num_psites)
        parts = [split(r.x) for r in all_results]
        stored = [SimpleNamespace(x=x, fun=r.fun, success=getattr(r, 'success', False),
                                  start_id=getattr(r, 'start_id', -1)) for (x, _), r in zip(parts, all_results)]
        start_shares = np.vstack([b for _, b in parts])
        report_x, shares = split(fit_x)
    r_regulators, r_n_reg, r_starts, r_sites = report_layout
    n_report = r_n_reg * n_genes + int(np.sum(1 + np.asarray(r_sites, dtype=int)))
    order = workbook_order([int(np.sum(np.asarray(row) >= 0)) for row in r_regulators], r_n_reg, n_report)
    save_multistart_solutions_npz(stored, out_dir / 'multistart_params.npz', order, baseline_share=start_shares)
    if c.plots:
        plot_multistart_summary_runtime_overlay(out_dir / 'multistart_summary.csv',
                                                out_path=out_dir / 'multistart_fun_vs_rank_runtime.png',
                                                figsize=(8, 8))

    status = {tf: beta_status(1 + int(r_sites[k])) for k, tf in enumerate(report_tf_ids)}
    report_labels = psite_labels_arr[:len(report_tf_ids)]
    if c.baseline_share:
        from types import SimpleNamespace
        _, final_alpha, final_beta = postprocess_results(SimpleNamespace(x=report_x), r_n_reg * n_genes, n_genes,
                                                         r_n_reg, r_starts, r_sites, report_reg_map, gene_ids,
                                                         report_tf_ids, report_labels, report_sources)
    else:
        _, final_alpha, final_beta = postprocess_results(result, n_alpha, n_genes, n_reg, beta_start_indices,
                                                         num_psites, reg_map, gene_ids, tf_ids, psite_labels_arr,
                                                         tf_sources)

    def objective(x, loss=loss_type, with_penalties=True):  # the fitted objective (KKT), or the data loss alone
        return objective_(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                          beta_start_indices, num_psites, loss, prediction_transform=transform,
                          penalties=penalties if with_penalties else None)

    geom_bounds = [(max(lo, 0.), hi) for lo, hi in bounds] if result.method == 'non-negative' else bounds
    geometry = ParameterGeometry(geom_bounds, regulators, beta_start_indices, num_psites, n_genes, n_reg, lin_cons)
    param_labels = [f"alpha {gene} {tf_ids[regulators[i, j]] if regulators[i, j] >= 0 else 'padding'}"
                    for i, gene in enumerate(gene_ids) for j in range(n_reg)]
    param_labels += [f'beta {tf} {label}' for k, tf in enumerate(tf_ids)
                     for label in [base_row(tf_sources[tf])[0] or 'TF', *psite_labels_arr[k][:num_psites[k]]]]
    eq_labels = [f'sum alpha {gene}' for gene in gene_ids] + [f'sum beta {tf}' for tf in tf_ids]
    kkt = kkt_report(fit_x, objective, geometry, eq_labels=eq_labels, param_labels=param_labels)
    logger.info('KKT diagnostics: ' + '; '.join(f"{r.condition} {r.residual:.3g} ({'pass' if r.passed else 'fail'})"
                                                for r in kkt.conditions.itertuples()))

    predictions = np.asarray(compute_predictions(fit_x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use,
                                                 n_genes, beta_start_indices, num_psites, transform))
    penalty_values = {} if penalties is None else \
        {f'penalty_term_{k}': float(v) for k, v in penalties.terms(fit_x, predictions).items()}
    from tfopt.local.utils.params import prediction_check
    raw = np.asarray(compute_predictions(fit_x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                                         beta_start_indices, num_psites, 'none'))  # before the transform
    pred_check = prediction_check(list(gene_ids), raw, logger=logger)
    negative = {'targets': int(pred_check['negative'].sum()), 'time_points': int(pred_check['negative_points'].sum())}
    if c.plots:
        plot_estimated_vs_observed(predictions, expression_matrix, gene_ids, c.time_points, regulators,
                                   tf_protein_matrix, tf_ids, num_targets=n_genes, save_path=out_dir)
    git = _git_info()
    metadata = {'tool': 'TFOpt', 'version': __version__, 'git_commit': git['commit'],
                'network_format': net['format'], 'network_input_sha256': net['input_sha256'],
                'network_edges_sha256': net['edges_sha256'], 'network_edges_file': net['edges_file'],
                'network_licences': '; '.join(net['licences'].get('licences', [])),
                'network_non_commercial': net['licences'].get('non_commercial'),
                'network_no_redistribution': net['licences'].get('no_redistribution'),
                'time_unit': 'min', 'value_type': 'linear_fc', 'weight_signs': WEIGHT_SIGNS['beta']}
    save_results_to_excel(gene_ids, report_tf_ids, final_alpha, final_beta, report_labels, expression_matrix,
                          predictions, result.fun, report_reg_map, filename=workbook, tf_sources=report_sources,
                          prediction_transform=transform, kkt_report=kkt, method=result.method,
                          prediction_check=pred_check, time_points=c.time_points, genes=prepared.genes,
                          entities=prepared.entities, metadata=metadata,
                          conditional={t['target_id'] for t in tf_data['conditional_targets']}, beta_status=status,
                          baseline=None if shares is None else dict(zip(gene_ids, shares)),
                          penalties=None if penalties is None else
                          {SUMMARY_LABELS[k[len('penalty_term_'):]]: v for k, v in penalty_values.items()})
    if c.fit_analysis and c.plots:
        from tfopt.fitanalysis.helper import Plotter
        plotter = Plotter(workbook, out_dir)
        for name in ('plot_alpha_distribution', 'plot_beta_barplots', 'plot_heatmap_abs_residuals',
                     'plot_goodness_of_fit', 'plot_kld', 'plot_pca', 'plot_boxplot_alpha', 'plot_boxplot_beta',
                     'plot_cdf_alpha', 'plot_cdf_beta', 'plot_time_wise_residuals'):
            getattr(plotter, name)()

    metrics = fit_metrics(expression_matrix, predictions)
    data_loss = float(objective(fit_x, loss_type if loss_type < 5 else 0, with_penalties=False))
    loss_record = {'loss_version': LOSS_VERSION,
                   'penalty_scale': float(penalty_scale(expression_matrix, T_use)) if loss_type in (5, 6) else None}
    diagnostics = {**loss_record, 'data_fitting_loss': data_loss,
                   'regularization_loss': result.fun - data_loss - sum(penalty_values.values()), **penalty_values,
                   'constraint_penalty': 0., 'total_penalized_objective': result.penalized_fun,
                   'start_seed': c.start_seed, 'prediction_transform': transform, 'n_starts': cfg.n_starts,
                   'jitter_frac': cfg.jitter_frac, 'seed': cfg.seed, 'n_jobs': cfg.n_jobs,
                   'threads_per_worker': cfg.threads_per_worker, 'success': result.success,
                   'accepted': getattr(result, 'accepted', None), 'message': result.message,
                   'constraint_violation': result.constr_violation, 'method': result.method, **metrics}
    diagnostics.update(optimality_diagnostics(fit_x, objective, geometry))
    diagnostics.update(final_error=result.final_error, runtime_s=result.runtime_s, nit=result.nit,
                       negative_prediction_targets=negative['targets'], **summary_columns(kkt))
    (out_dir / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    if c.copy_to_ode_data_dir is not None:
        export_to_ode_data_dir(workbook, c.copy_to_ode_data_dir, enabled=True)

    selected = int(getattr(result, 'start_id', -1))
    provenance = {
        'tfopt_version': __version__,
        'git': git,
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'python': platform.python_version(),
        'config': c.to_dict(),
        'seeds': {'start_seed': c.start_seed, 'multistart': [int(cfg.seed + i) for i in range(cfg.n_starts)]},
        'selected_start': selected,
        'selected': {'objective': float(result.fun), 'success': bool(result.success),
                     'accepted': bool(getattr(result, 'accepted', False)), 'method': result.method},
        # input1, input3, input4: the tables the model read; *_source and ids: the files the user gave.
        'inputs': [{'name': n, 'path': str(p), 'sha256': _sha256(p), 'bytes': Path(p).stat().st_size}
                   for n, p in (*model_inputs.items(), *((k if k == 'ids' else f'{k}_source', p)
                                                         for k, p in prepared.sources.items()))],
        'network_folder': str(prepared.network_folder),
        'study': prepared.study,
        'network_provenance': net,
        'identifiers': {'scheme': 'ptmweave',
                        'unresolved': prepared.unresolved[prepared.unresolved['status'].isin(STATUSES)]
                        .to_dict(orient='records')},
        'time': prepared.time,
        'values': prepared.values,
        'weight_signs': WEIGHT_SIGNS,
        'genes': prepared.genes,
        'tf_sources': source_counts(report_sources.values()),
        'gaps': prepared.gaps,
        'tf_data': tf_data,
        **({} if shares is None else {'baseline_share': _baseline_record(gene_ids, shares)}),
        'negative_predictions': negative,
        'loss': {'type': loss_type, 'name': LOSS_TYPES[loss_type], **loss_record, **strengths,
                 'penalties': None if penalties is None else penalties.record()},
        'kkt': {'source': kkt.source, 'passed': kkt.passed, 'conditions': kkt.conditions.to_dict(orient='records')},
    }
    (out_dir / 'run_config.json').write_text(json.dumps(provenance, indent=2, default=str))

    if c.report:
        for gene in gene_ids:
            gene_dir = out_dir / str(gene)
            for path in out_dir.glob(f'{gene}_*'):
                if path.is_file():
                    gene_dir.mkdir(exist_ok=True)
                    shutil.move(str(path), str(gene_dir / path.name))
        from tfopt.local.exporter import latexit
        latexit.main(out_dir)
        create_report(out_dir)
    bundle_path = None
    if c.bundle:
        from tfopt.bundle import make_bundle
        folder = out_dir / f'{out_dir.name}.tfopt'
        bundle_path = make_bundle(out_dir, out_dir=folder, zip=True)
        shutil.rmtree(folder)
        logger.info(f'Run bundle: {bundle_path}')
    logger.info(f'[Local] Report & Results {out_dir}')
    return RunResult(config=c, results_dir=out_dir, workbook=workbook, best_objective=float(result.fun),
                     selected_start=selected, success=bool(result.success),
                     accepted=bool(getattr(result, 'accepted', False)), multistart=summary, kkt=kkt,
                     diagnostics=diagnostics, bundle=bundle_path)


# ----------------------------------------------------------------------------------------------- results

@dataclass
class Results:
    """A results folder read back by `read_results`.

    Attributes:
        results_dir (Path): The folder.
        workbook (Path): The results workbook.
        sheets (dict[str, DataFrame]): Every sheet of the workbook.
        multistart (DataFrame): The multistart summary (one row per start).
        run_config (dict | None): ``run_config.json`` if present.
        diagnostics (dict | None): ``diagnostics.json`` if present.
        best_objective (float): The smallest objective over the starts.
    """

    results_dir: Path
    workbook: Path
    sheets: dict
    multistart: pd.DataFrame
    run_config: dict | None
    diagnostics: dict | None
    best_objective: float


def _find(results_dir: Path, name: str) -> Path:
    for candidate in (results_dir / name, results_dir / 'General' / name):
        if candidate.exists():
            return candidate
    hits = sorted(results_dir.rglob(name))
    if not hits:
        raise FileNotFoundError(f'{name} not found in {results_dir}')
    return hits[0]


def read_results(results_dir, out_file='tfopt_results.xlsx') -> Results:
    """Read a results folder written by `run` (or by ``tfopt-local``).

    Args:
        results_dir (str | Path): The results folder.
        out_file (str): Name of the workbook.

    Returns:
        Results: Workbook sheets, multistart summary and provenance.
    """
    results_dir = Path(results_dir)
    workbook = _find(results_dir, out_file)
    sheets = pd.read_excel(workbook, sheet_name=None)
    multistart = pd.read_csv(_find(results_dir, 'multistart_summary.csv'))
    rc, dj = results_dir / 'run_config.json', results_dir / 'diagnostics.json'
    return Results(results_dir, workbook, sheets, multistart,
                   json.loads(rc.read_text()) if rc.exists() else None,
                   json.loads(dj.read_text()) if dj.exists() else None,
                   float(multistart['fun'].min()))
