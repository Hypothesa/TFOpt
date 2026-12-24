"""Read-only TFOpt workbook, time-grid and legacy raw-signal interpretation."""
from dataclasses import dataclass
from pathlib import Path
import io
import re
import tomllib

import numpy as np
import pandas as pd



def analysis_config(conf=None):
    """Read the same base/local fields as the optimizer, without changing globals."""
    from config_loader import config_path
    path = Path(conf) if conf is not None else config_path()
    with path.open('rb') as source:
        raw = tomllib.load(source)
    cfg = dict(raw.get('tfopt', {}))
    cfg.update(cfg.get('modes', {}).get('local', {}))
    cfg['_root'] = path.resolve().parent
    cfg['_paths'] = raw.get('paths', {})
    return cfg


def read_table(source):
    if isinstance(source, pd.DataFrame):
        return source.copy(deep=True)
    return pd.read_csv(io.BytesIO(source) if isinstance(source, bytes) else source, float_precision='round_trip')


def require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'{name}: missing columns {sorted(missing)}')
    if frame.columns.duplicated().any():
        raise ValueError(f'{name}: duplicate column names')


def identifiers(frame, columns, name):
    frame = frame.copy()
    require_columns(frame, columns, name)
    for column in columns:
        if frame[column].isna().any():
            raise ValueError(f'{name}: missing {column} identifier')
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq('').any():
            raise ValueError(f'{name}: empty {column} identifier')
    if frame.duplicated(columns).any():
        raise ValueError(f'{name}: duplicate identifiers {columns}')
    return frame


def time_grid(frame, configured=None):
    """Columns named by their time (TFOpt >= 0.3), or the x1..xN of older workbooks against the RNA times."""
    require_columns(frame, ['mRNA'], 'Time-series sheet')
    columns = [c for c in frame.columns if c != 'mRNA']
    if not columns:
        raise ValueError('No time-series columns')
    if all(re.fullmatch(r'x[1-9]\d*', str(c)) for c in columns):
        columns = sorted(columns, key=lambda c: int(str(c)[1:]))
        if [int(str(c)[1:]) for c in columns] != list(range(1, len(columns) + 1)):
            raise ValueError('Ordinal time columns must be consecutive x1..xN')
        if configured is None:
            raise ValueError('x1..xN time columns need the configured RNA time grid (time_points); '
                             'TFOpt has no built-in time grid')
        points = np.asarray(configured, dtype=float)
        if points.ndim != 1 or len(points) < len(columns):
            raise ValueError('Configured RNA grid is shorter than the workbook time series')
        points = points[:len(columns)]
    else:
        try:
            columns = sorted(columns, key=lambda c: float(c))
            points = np.asarray([float(c) for c in columns])
        except (TypeError, ValueError) as exc:
            raise ValueError('Time headers must be x1..xN or literal numeric times') from exc
    if not np.isfinite(points).all() or np.any(np.diff(points) <= 0):
        raise ValueError('Time points must be finite and strictly increasing')
    return columns, points


def aligned_series(observed, estimated, configured=None):
    """Outer-align rows by mRNA; preserve missing rows/values as NaN, never zero."""
    observed = identifiers(observed, ['mRNA'], 'Observed')
    estimated = identifiers(estimated, ['mRNA'], 'Estimated')
    columns, times = time_grid(observed, configured)
    other_columns, other_times = time_grid(estimated, configured)
    if columns != other_columns or not np.array_equal(times, other_times):
        raise ValueError('Observed and Estimated time columns do not align')
    genes = list(dict.fromkeys([*observed['mRNA'], *estimated['mRNA']]))
    if not genes:
        raise ValueError('Observed and Estimated contain no mRNAs')
    obs = observed.set_index('mRNA')[columns].apply(pd.to_numeric, errors='raise').reindex(genes)
    est = estimated.set_index('mRNA')[columns].apply(pd.to_numeric, errors='raise').reindex(genes)
    return obs, est, times


@dataclass
class Workbook:
    alpha: pd.DataFrame
    beta: pd.DataFrame
    observed: pd.DataFrame
    estimated: pd.DataFrame
    metrics: pd.DataFrame
    times: np.ndarray
    prediction_transform: str = 'clip'
    #: Baseline share b per target (Alpha Values "Baseline Share", setting baseline_share); None without it.
    baseline: pd.Series | None = None


def load_workbook(source, time_points=None):
    """Parse the exporter's exact TFOpt schema; target Psite columns are not used."""
    if isinstance(source, dict):
        sheets = {k: v.copy(deep=True) for k, v in source.items()}
    else:
        sheets = pd.read_excel(io.BytesIO(source) if isinstance(source, bytes) else source, sheet_name=None)
    required = {'Alpha Values', 'Beta Values', 'Observed', 'Estimated', 'Optimization Results'}
    if not required.issubset(sheets):
        raise ValueError(f'Workbook missing sheets: {sorted(required-set(sheets))}')
    alpha = identifiers(sheets['Alpha Values'], ['mRNA', 'TF'], 'Alpha Values')
    beta = identifiers(sheets['Beta Values'], ['TF'], 'Beta Values') if sheets['Beta Values'].empty else sheets['Beta Values'].copy()
    require_columns(alpha, ['mRNA', 'TF', 'Value'], 'Alpha Values')
    require_columns(beta, ['TF', 'PSite', 'Value'], 'Beta Values')
    if beta['TF'].isna().any() or beta['TF'].astype(str).str.strip().eq('').any():
        raise ValueError('Beta Values: missing TF identifier')
    beta['TF'] = beta['TF'].astype(str).str.strip()
    beta['PSite'] = beta['PSite'].fillna('').astype(str).str.strip()
    if beta.duplicated(['TF', 'PSite']).any():
        raise ValueError('Beta Values: ambiguous duplicate TF/PSite')
    if 'Source' in beta.columns:  # T6: the series behind each TF-level beta
        beta['Source'] = beta['Source'].fillna('').astype(str).str.strip()
        tf_level = beta['PSite'] == ''
        if not beta.loc[tf_level, 'Source'].isin(['protein', 'mrna', 'first_site']).all() \
                or not beta.loc[~tf_level, 'Source'].isin(['site', '']).all():
            raise ValueError('Beta Values: Source must be protein|mrna|first_site on TF rows and site on site rows')
    for name, frame in [('Alpha Values', alpha), ('Beta Values', beta)]:
        frame['Value'] = pd.to_numeric(frame['Value'], errors='raise')
        if not np.isfinite(frame['Value']).all():
            raise ValueError(f'{name}: non-finite coefficients')
    if ((alpha['Value'] < -1e-8) | (alpha['Value'] > 1 + 1e-8)).any():
        raise ValueError('Alpha Values must lie in [0,1]')
    baseline = None
    if 'Baseline Share' in alpha.columns:  # prediction = transform(b + (1 - b) * sum alpha A)
        alpha['Baseline Share'] = pd.to_numeric(alpha['Baseline Share'], errors='raise')
        baseline = alpha.groupby('mRNA', sort=False)['Baseline Share'].first()
        if not np.isfinite(baseline).all() or ((baseline < -1e-8) | (baseline > 1 + 1e-8)).any():
            raise ValueError('Alpha Values: Baseline Share must lie in [0,1]')
    if not alpha.empty and not np.allclose(alpha.groupby('mRNA')['Value'].sum(), 1., atol=1e-6, rtol=0):
        raise ValueError('Alpha Values must sum to one per target')
    for tf, group in beta.groupby('TF', sort=False):
        # A TF fitted from its sites alone has no TF-level row (issue #24); only a Source column can say so.
        if (group['PSite'] == '').sum() != 1 and not ('Source' in group and (group['Source'] == 'site').all()):
            raise ValueError(f'{tf}: exactly one blank PSite protein beta is required')
        if not np.isclose(group['Value'].sum(), 1., atol=1e-6, rtol=0):
            raise ValueError(f'{tf}: beta coefficients must sum to one')
    obs, est, times = aligned_series(sheets['Observed'], sheets['Estimated'], time_points)
    if not set(alpha['mRNA']).issubset(obs.index):
        raise ValueError('Alpha Values reference targets absent from the time-series sheets')
    metrics = sheets['Optimization Results'].copy()
    require_columns(metrics, ['Metric', 'Value'], 'Optimization Results')
    row = metrics.loc[metrics['Metric'] == 'Prediction transform', 'Value']
    transform = str(row.iloc[0]).strip() if len(row) else 'clip'   # workbooks before I2 used clip
    if transform not in ('clip', 'none', 'softplus'):
        raise ValueError(f'Optimization Results: unknown Prediction transform {transform!r}')
    return Workbook(alpha, beta, obs, est, metrics, times, transform, baseline)


def workbook_signals(input1, beta, observed, rna_times, input3=None, ms_time_points=None, alignment='by_time'):
    """Signals named by a workbook's Beta "Source" column (T6): the series the optimizer actually used.

    Source "protein": the TF's input1 protein row (empty Psite); "mrna": its input3 row (the Observed row when no
    input3 is given); "first_site": its first S_/T_/Y_ input1 row (legacy control); site rows: their own input1 row.
    input1 series are taken at the RNA times by actual time (processing.tfseries.align_to_rna). Missing vectors stay
    unavailable; without input1 nothing is reconstructed.
    """
    from tfopt.processing.tfseries import align_to_rna
    from tfopt.processing.timecols import grid_minutes, time_columns
    if input1 is None:
        return {}, {}
    raw = read_table(input1)
    require_columns(raw, ['GeneID', 'Psite'], 'input1')
    columns = [c for c in raw.columns if c not in ('GeneID', 'Psite')]
    if not columns:
        raise ValueError('input1 has no time-series columns')
    if all(re.fullmatch(r'x[1-9]\d*', str(c)) for c in columns):  # the inputs of a TFOpt <= 0.2 run
        if ms_time_points is None:
            raise ValueError('x1..xN columns need the MS times of the run (ms_time_points); '
                             'TFOpt has no built-in time grid')
        ms = ms_time_points
    else:
        ms = grid_minutes(columns, (), what='input1')
        time_columns(columns, (), grid=ms_time_points, what='input1')  # refuses times other than the run's
    if raw['GeneID'].isna().any() or raw['GeneID'].astype(str).str.strip().eq('').any():
        raise ValueError('input1 has a missing TF identifier')
    raw['GeneID'] = raw['GeneID'].astype(str).str.strip()
    raw['Psite'] = raw['Psite'].fillna('').astype(str).str.strip()
    if raw.duplicated(['GeneID', 'Psite']).any():
        raise ValueError('input1 contains ambiguous duplicate signals')
    values = raw[columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    aligned = align_to_rna(np.nan_to_num(values, nan=0.0), ms, rna_times, alignment)
    aligned[~np.isfinite(values).all(axis=1)] = np.nan
    rows = {(g, p): k for k, (g, p) in enumerate(zip(raw['GeneID'], raw['Psite']))}
    first = {}
    for k, (g, p) in enumerate(zip(raw['GeneID'], raw['Psite'])):
        if p.startswith(('S_', 'T_', 'Y_')):
            first.setdefault(g, k)
    rna = observed if input3 is None else identifiers(read_table(input3), ['GeneID'], 'input3').set_index('GeneID')
    vectors, sources = {}, {}
    for row in beta.itertuples(index=False):
        tf, site, kind = row.TF, row.PSite, getattr(row, 'Source', None)
        vector, label = None, None
        if site != '':
            if (tf, site) in rows:
                vector, label = aligned[rows[(tf, site)]], 'input1 phosphosite'
        elif kind == 'protein':
            if (tf, '') in rows:
                vector, label = aligned[rows[(tf, '')]], 'input1 protein'
        elif kind == 'mrna':
            if tf in rna.index:
                vector = pd.to_numeric(rna.loc[tf], errors='coerce').to_numpy(dtype=float)[:len(rna_times)]
                label = 'input3 mRNA fallback' if input3 is not None else 'Observed mRNA fallback'
        elif kind == 'first_site':
            if tf in first:
                vector, label = aligned[first[tf]], 'input1 first phosphosite (legacy_first_site)'
        else:
            raise ValueError(f'{tf}: unknown Beta Source {kind!r}')
        if label is not None:
            sources[(tf, site)] = label
        if vector is not None and len(vector) == len(rna_times) and np.isfinite(vector).all():
            vectors[(tf, site)] = vector
    return vectors, sources


def legacy_signals(input1, observed, n_time, input3=None):
    """Reproduce first-accepted-row protein proxy, five-column drop and RNA fallback.

    Used only for workbooks without a Beta "Source" column (written before T6, e.g. the shipped workbook), which
    were fitted with this loader (KNOWN_ISSUES T6/T6c). Newer workbooks use ``workbook_signals``.

    No input1 means source selection is unknown: even a matching observed mRNA
    cannot then be assumed to be the original TF signal. Missing vectors remain
    unavailable. Protein keys use blank PSite, matching the fitted workbook.
    """
    if input1 is None:
        return {}, {}
    raw = read_table(input1)
    require_columns(raw, ['GeneID', 'Psite'], 'input1')
    columns = [c for c in raw.columns if c not in ('GeneID', 'Psite')]
    if not columns:
        raise ValueError('input1 has no time-series columns')
    columns = columns[5:] if len(columns) >= 14 else columns
    vectors, sources, seen = {}, {}, set()
    for _, row in raw.iterrows():
        site = str(row['Psite']).strip()
        if not site.startswith(('S_', 'T_', 'Y_')):
            continue
        if pd.isna(row['GeneID']) or not str(row['GeneID']).strip():
            raise ValueError('input1 has a missing TF identifier')
        tf = str(row['GeneID']).strip()
        key = (tf, '' if tf not in seen else site)
        seen.add(tf)
        if key in sources:
            raise ValueError(f'input1 contains ambiguous duplicate signal {key}')
        sources[key] = 'input1 protein proxy' if key[1] == '' else 'input1 phosphosite'
        values = pd.to_numeric(row[columns], errors='coerce').to_numpy(dtype=float)[:n_time]
        if len(values) == n_time and np.isfinite(values).all():
            vectors[key] = values
    fallback = observed
    if input3 is not None:
        fallback = identifiers(read_table(input3), ['GeneID'], 'input3').set_index('GeneID')
    for tf, row in fallback.iterrows():
        if str(tf) in seen:
            continue
        values = pd.to_numeric(row, errors='coerce').to_numpy(dtype=float)[:n_time]
        if len(values) == n_time and np.isfinite(values).all():
            vectors[(str(tf), '')] = values
            sources[(str(tf), '')] = 'input3 mRNA fallback' if input3 is not None else 'Observed mRNA fallback'
    return vectors, sources
