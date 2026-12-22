"""Analyses of a TFOpt results folder as library functions returning tidy tables (as kinopt.analysis).

``network_readout(results_dir)`` gives the signed regulatory contributions, TF removal (knockout) effects,
dominance, loads, bound pressure and network edges (``tfopt.fitanalysis.regulatory.analyze``);
``curve_similarity(observed, estimated, time_points)`` the discrete Fréchet distance per target
(``tfopt.fitanalysis.curves``). ``load_run(results_dir)`` reads a results folder with the settings its run recorded
in ``run_config.json`` (inputs, grids, β bounds, alignment).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tfopt.fitanalysis.curves import curve_similarity as _curve_similarity


@dataclass
class Run:
    """A results folder: its workbook (parsed), time grids and recorded settings."""

    results_dir: Path
    workbook: object
    observed: pd.DataFrame
    estimated: pd.DataFrame
    time_points: list
    config: dict


def load_run(results_dir, out_file='tfopt_results.xlsx', time_points=None) -> Run:
    """Read a results folder (workbook and run_config.json). The RNA grid is the one the run recorded in
    run_config.json, else ``time_points`` (required then: TFOpt has no built-in grid)."""
    from tfopt.api import _find
    from tfopt.fitanalysis.workbook import load_workbook
    results_dir = Path(results_dir)
    rc = results_dir / 'run_config.json'
    record = json.loads(rc.read_text()) if rc.exists() else {}
    config = dict(record.get('config', {}))
    # The analyses read the tables the model read (minutes, linear fold changes, canonical ids), not the user's files.
    config.update({i['name']: i['path'] for i in record.get('inputs', []) if i['name'] in ('input1', 'input3')})
    times = config.get('time_points', time_points)
    if times is None:
        raise ValueError(f'{results_dir} has no run_config.json with time_points; pass time_points')
    workbook = load_workbook(_find(results_dir, config.get('out_file', out_file)), times)
    return Run(results_dir, workbook, workbook.observed.reset_index(), workbook.estimated.reset_index(),
               list(times), config)


def _with_site_ids(table):
    """Add ``site_id`` (the canonical id of the TF or of its phosphosite) to a table with TF and PSite columns, for
    runs whose TFs are accessions."""
    from tfopt.processing.ids import is_accession
    from tfopt.processing.prepare import entity_id
    if not {'TF', 'PSite'} <= set(table.columns) or not table['TF'].map(is_accession).all():
        return table
    return table.assign(site_id=[entity_id(tf, site) for tf, site in zip(table['TF'], table['PSite'])])


def network_readout(results_dir, input1=None, input3=None, *, bound_tol=1e-6, n_early=3, n_late=3,
                    renormalize=False) -> dict:
    """Every regulatory analysis table of a results folder, as tidy DataFrames (keyed by table name).

    input1/input3 default to the paths the run recorded (run_config.json); without input1 the signal
    reconstruction and knockouts are unavailable (warnings), the workbook estimates remain.
    """
    from tfopt.fitanalysis.regulatory import analyze
    run = load_run(results_dir)
    c = run.config
    input1 = input1 if input1 is not None else (c.get('input1') if c.get('input1') and Path(c['input1']).exists() else None)
    input3 = input3 if input3 is not None else (c.get('input3') if c.get('input3') and Path(c['input3']).exists() else None)
    result = analyze(run.workbook, input1, input3, lower_bound=c.get('lower_bound', -4.0),
                     upper_bound=c.get('upper_bound', 4.0), bound_tol=bound_tol, n_early=n_early, n_late=n_late,
                     renormalize=renormalize, ms_time_points=c.get('ms_time_points'),
                     ms_alignment=c.get('ms_alignment', 'by_time'))
    tables = {name: _with_site_ids(t) for name, t in result.tables.items()}
    tables['warnings'] = pd.DataFrame({'warning': result.warnings})
    return tables


def curve_similarity(observed, estimated, time_points=None, normalize_time=True) -> pd.DataFrame:
    """Discrete Fréchet distance between observed and estimated series per target (rows), with a summary row set
    in ``DataFrame.attrs['summary']``."""
    rows, summary = _curve_similarity(observed, estimated, time_points, normalize_time)
    rows.attrs['summary'] = summary
    return rows
