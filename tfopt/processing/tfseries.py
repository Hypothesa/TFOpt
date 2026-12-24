"""TF base series X_i, site series S_is and their time alignment (KNOWN_ISSUES T6, T6c; DECISIONS_T6).

Approved model (DECISIONS_T6 1). Only the regulator base series X_i is selected here:

    X_i(t) = P_i(t)  if TF i has an input1 protein row (empty Psite)    source "protein"
           = R_i(t)  otherwise, if TF i has input3 mRNA                 source "mrna" (logged)
    A_i(t) = beta_i0 * X_i(t) + sum_s beta_is * S_is(t)                 (S_is: the TF's own input1 sites)

A TF with neither, but with sites, is fitted from its sites alone (issue #24):

    A_i(t) = sum_s beta_is * S_is(t),  sum_s beta_is = 1                source: the label of its first site (logged)

Its first site takes the place of X_i in the arrays, so there is no beta_i0; ``base_row`` gives the label of that beta.
A TF without any series is excluded with its edges (logged).

A TF acts as a protein, so its activity is built from its protein and its own sites, as KinOpt builds a kinase's
activity; the TF's own mRNA is a fallback proxy only.

Settings (``tf_protein_source``):
  "protein_then_mrna"  the approved default above;
  "mrna"               X_i = input3 mRNA for every TF (TFs without mRNA are excluded);
  "legacy_first_site"  the shipped behaviour (former iodata.py:93-100): rows whose Psite does not start with
                       S_/T_/Y_ (including protein rows) are skipped and the TF's first remaining row is X_i, labelled
                       "first_site"; TFs without such rows use their mRNA. For the control run only.

Time alignment (``ms_alignment``, T6c). input1 is on the MS grid, input3 on the RNA grid. Every input1 series is
taken at the RNA times, matched by actual time from the configured grids:
  "by_time"          the value itself where the MS grid has the RNA time, otherwise PCHIP over the full MS grid;
  "legacy_position"  the last len(RNA) columns, the shipped behaviour (pairs RNA 15 min with MS 16 min).
"""
from dataclasses import dataclass, field
import logging

import numpy as np
import pandas as pd

from tfopt.processing.timecols import time_columns

log = logging.getLogger('tfopt.series')

SOURCES = ('protein_then_mrna', 'mrna', 'legacy_first_site')
ALIGNMENTS = ('by_time', 'legacy_position')
SITE_PREFIXES = ('S_', 'T_', 'Y_')
TF_LEVEL = ('protein', 'mrna', 'first_site')   # sources of a TF-level series; any other source is a site label


def base_row(source):
    """PSite label and Source of a TF's first beta: the TF level, or the first site of a TF that has only sites."""
    return ('', source) if source in TF_LEVEL else (source, 'site')


def source_counts(sources):
    """Number of TFs per kind of base series; ``site`` counts the TFs fitted from their sites alone."""
    kinds = [s if s in TF_LEVEL else 'site' for s in sources]
    return {kind: kinds.count(kind) for kind in (*TF_LEVEL, 'site')}


def gap_notes(prepared, sources, tf_protein_source='protein_then_mrna'):
    """What an incomplete series means for each TF that has edges, in words (``prepared.gaps``; issue #24)."""
    edges = prepared.input4
    tfs = set(edges.loc[edges['Target'].isin(set(prepared.input3['GeneID'])), 'Source'])
    notes = []
    for g in prepared.gaps:
        tf, source = g['accession'], sources.get(g['accession'])
        at = f"no value at {', '.join(f'{t:g}' for t in g['times_min'])} min"
        tf_level = not g['psite']
        if tf not in tfs or (tf_level and (source == 'protein' if g['input'] == 'input3' else
                                           tf_protein_source != 'protein_then_mrna') and not g['filled']):
            continue                          # no TF of the fit, or a series the fit would not have used
        what = f"{g['input']} {g['label']}"
        if g['filled']:
            notes.append(f'{what}: {at}; filled by interpolation')
        elif not tf_level:
            notes.append(f'{what}: {at}; the site is left out')
        else:
            used = ('the TF has no other series and is dropped with its edges' if source is None else
                    'its mRNA is used instead' if source == 'mrna' else 'its phosphosites alone are used')
            notes.append(f'{what}: {at}; {used}')
    return notes


def _grid(points, name):
    grid = np.asarray(points, dtype=float)
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError(f'{name} time points must be finite and strictly increasing')
    return grid


def ms_rna_pairing(ms_time_points, rna_time_points):
    """Positional pairing of the last len(RNA) MS columns with the RNA columns, flagged where times differ."""
    ms, rna = _grid(ms_time_points, 'MS'), _grid(rna_time_points, 'RNA')
    if len(ms) < len(rna):
        raise ValueError('The MS grid is shorter than the RNA grid')
    tail = ms[len(ms) - len(rna):]
    return [{'rna_time': float(r), 'positional_ms_time': float(m), 'equal': bool(r == m)} for r, m in zip(rna, tail)]


def align_to_rna(values, ms_time_points, rna_time_points, alignment='by_time'):
    """input1 series on the MS grid (last axis) at the RNA times; values at shared times are copied unchanged."""
    ms, rna = _grid(ms_time_points, 'MS'), _grid(rna_time_points, 'RNA')
    values = np.asarray(values, dtype=float)
    if values.ndim not in (1, 2) or values.shape[-1] != len(ms):
        raise ValueError(f'input1 series has {values.shape[-1] if values.ndim else 0} values; '
                         f'the MS grid has {len(ms)} time points')
    if alignment == 'legacy_position':
        if len(ms) < len(rna):
            raise ValueError('The MS grid is shorter than the RNA grid')
        return values[..., len(ms) - len(rna):].copy()
    if alignment != 'by_time':
        raise ValueError(f'Unknown ms_alignment {alignment!r}; use one of {ALIGNMENTS}')
    position = {float(t): k for k, t in enumerate(ms)}
    shared = [k for k, t in enumerate(rna) if float(t) in position]
    missing = [k for k, t in enumerate(rna) if float(t) not in position]
    out = np.empty(values.shape[:-1] + (len(rna),))
    out[..., shared] = values[..., [position[float(rna[k])] for k in shared]]
    if missing:
        outside = [float(t) for t in rna[missing] if t < ms[0] or t > ms[-1]]
        if outside:
            from tfopt.processing.timecols import format_time
            raise ValueError(f"RNA times [{', '.join(map(format_time, outside))}] min are outside the MS grid "
                             f"({format_time(ms[0])} to {format_time(ms[-1])} min; times in minutes, whatever the "
                             "study's unit) and cannot be interpolated; TFOpt does not extrapolate. Measure protein and phospho at those times, or leave them out "
                             "of the mRNA")
        from scipy.interpolate import PchipInterpolator
        out[..., missing] = PchipInterpolator(ms, values, axis=-1)(rna[missing])
    return out


@dataclass
class TFSeries:
    tf_ids: list
    protein: dict                 # tf -> X_i at the RNA times
    sites: dict                   # tf -> list of S_is at the RNA times
    labels: dict                  # tf -> list of site labels, aligned with ``sites``
    sources: dict                 # tf -> "protein" | "mrna" | "first_site" | label of its first site (sites only)
    excluded: dict = field(default_factory=dict)   # tf -> reason
    pairing: list = field(default_factory=list)


def build_tf_series(input1, input3, *, source='protein_then_mrna', ms_time_points=None, rna_time_points=None,
                    alignment='by_time'):
    """Select X_i and S_is per TF from input1 (GeneID, Psite, MS columns) and input3 (GeneID, RNA columns).

    Every gene of input1/input3 is a candidate TF; ``log_tf_sources`` reports the sources of the TFs that regulate.
    """
    if source not in SOURCES:
        raise ValueError(f'Unknown tf_protein_source {source!r}; use one of {SOURCES}')
    if alignment not in ALIGNMENTS:
        raise ValueError(f'Unknown ms_alignment {alignment!r}; use one of {ALIGNMENTS}')
    if ms_time_points is None or rna_time_points is None:
        raise ValueError('ms_time_points and rna_time_points are required (from the configuration); '
                         'TFOpt has no built-in time grid')
    ms, rna = list(ms_time_points), list(rna_time_points)
    pairing = ms_rna_pairing(ms, rna) if len(ms) >= len(rna) else []
    if alignment == 'legacy_position':
        for p in pairing:
            if not p['equal']:
                log.warning('legacy_position pairs RNA %g min with MS %g min (T6c)', p['rna_time'],
                            p['positional_ms_time'])
    raw = input1.copy()
    for column in ('GeneID', 'Psite'):
        if column not in raw.columns:
            raise ValueError(f'input1: missing column {column}')
    ms_cols = time_columns(raw.columns, ('GeneID', 'Psite'), what='input1', warn=False)
    if len(ms_cols) != len(ms):
        raise ValueError(f'input1 has {len(ms_cols)} time columns; the configured MS grid has {len(ms)}')
    ms_cols = time_columns(raw.columns, ('GeneID', 'Psite'), grid=ms, what='input1')
    rna_frame = input3.copy()
    rna_cols = time_columns(rna_frame.columns, ('GeneID',), what='input3', warn=False)
    if len(rna_cols) != len(rna):
        raise ValueError(f'input3 has {len(rna_cols)} time columns; the configured RNA grid has {len(rna)}')
    rna_cols = time_columns(rna_frame.columns, ('GeneID',), grid=rna, what='input3')

    aligned = align_to_rna(raw[ms_cols].to_numpy(dtype=float), ms, rna, alignment)
    protein_row, first_site, site_rows, order = {}, {}, {}, []
    for (gene, psite), series in zip(raw[['GeneID', 'Psite']].itertuples(index=False, name=None), aligned):
        tf = str(gene).strip()
        psite = '' if pd.isna(psite) else str(psite).strip()
        is_site = psite.startswith(SITE_PREFIXES)
        if source == 'legacy_first_site':
            if not is_site:
                continue                      # the shipped loader skipped protein rows
            if tf not in first_site:
                order.append(tf)
                first_site[tf] = (psite, series)
                continue
        elif tf not in order:
            order.append(tf)
        if psite == '':
            if tf in protein_row:
                raise ValueError(f'input1: duplicate protein row for {tf}')
            protein_row[tf] = series
        elif is_site:
            own = site_rows.setdefault(tf, [])
            if psite in [label for label, _ in own]:
                raise ValueError(f'input1: duplicate site {tf} {psite}')
            own.append((psite, series))
        else:
            log.debug('input1 %s %s: Psite is neither empty nor S_/T_/Y_; row ignored', tf, psite)
    mrna = {}
    for gene, *values in rna_frame[['GeneID', *rna_cols]].itertuples(index=False, name=None):
        mrna.setdefault(str(gene).strip(), np.asarray(values, dtype=float))

    tf_ids, protein, sites, labels, sources, excluded = [], {}, {}, {}, {}, {}
    for tf in [*order, *[g for g in mrna if g not in order]]:
        own = site_rows.get(tf, [])
        if source == 'protein_then_mrna' and tf in protein_row:
            x, kind = protein_row[tf], 'protein'
        elif source == 'legacy_first_site' and tf in first_site:
            x, kind = first_site[tf][1], 'first_site'
        elif tf in mrna:
            x, kind = mrna[tf], 'mrna'
        elif source == 'protein_then_mrna' and own:
            (kind, x), own = own[0], own[1:]
        else:
            reason = 'no input1 row and no input3 mRNA' if source != 'mrna' else 'no input3 mRNA'
            if source == 'legacy_first_site':
                reason = 'no input1 S_/T_/Y_ row and no input3 mRNA'
            excluded[tf] = reason     # logged by the caller for TFs that have edges
            continue
        tf_ids.append(tf)
        protein[tf] = x
        sites[tf] = [s for _, s in own]
        labels[tf] = [label for label, _ in own]
        sources[tf] = kind
    return TFSeries(tf_ids, protein, sites, labels, sources, excluded, pairing)


def log_tf_sources(series, reg_map, logger=log):
    """Log the mRNA fallbacks and exclusions of the TFs that have edges; returns the dropped edges."""
    used = list(dict.fromkeys(tf for tfs in reg_map.values() for tf in tfs))
    for tf in used:
        if series.sources.get(tf) == 'mrna':
            logger.info('TF %s: base series X is its input3 mRNA (fallback; no input1 protein row used)', tf)
        elif tf in series.sources and series.sources[tf] not in TF_LEVEL:
            logger.info('TF %s: no protein row and no mRNA; fitted from its phosphosites alone', tf)
    dropped = [(tf, gene) for gene, tfs in reg_map.items() for tf in tfs if tf not in series.sources]
    for tf, gene in dropped:
        reason = series.excluded.get(tf, 'no input1 or input3 series')
        logger.warning('Edge %s -> %s excluded: TF %s has %s', tf, gene, tf, reason)
    counts = source_counts(series.sources[tf] for tf in used if tf in series.sources)
    logger.info('TF base series: %s; %d edges excluded', counts, len(dropped))
    return dropped
