"""Independent reference for T6/T6c: rebuild Estimated from the inputs and a workbook's α/β.

Deliberately written without TFOpt code so it can check the pipeline (DECISIONS_T6 1, T6c):
  X_i = input1 protein row (Source "protein") | input3 mRNA (Source "mrna") | first S/T/Y row ("first_site", legacy)
  A_i = β_i0·X_i + Σ_s β_is·S_is ;  R̂_j = clip(Σ_i α_ji·A_i, 0)
input1 series are taken at the RNA times: directly where the MS grid has the time, else PCHIP over the MS grid
("by_time"), or the last len(RNA) columns ("legacy_position", the shipped behaviour).
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

MS_TIMES = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
RNA_TIMES = [4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]

# Shipped data (KNOWN_ISSUES T6). Identical copies in phoskintime-mx/data, phoskintime/data (and KinOpt/data for input1).
SHIPPED_SHA256 = {
    'input1.csv': '77465515425a14632e4285a9f5b7276c09ad5cc6efe98085c22e311d8b0baec5',
    'input3.csv': 'bf158db1dd9dbf640f0e15138f520b85e5acfd995610b47d458f71aba030edec',
    'input4.csv': 'af24aa2fb575293d5e42c701d0a9bf9a44a37aec5759ae30632003125cbb03b7',
    'tfopt_results.xlsx': '8ff6c0120929644c525a4c02481471ef93daa84f482ca86aa4360493d8423b74',
}


def shipped_data_dir():
    """Directory named by TFOPT_T6_DATA whose files match the recorded sha256s, else None."""
    value = os.environ.get('TFOPT_T6_DATA')
    if not value:
        return None
    root = Path(value)
    for name, digest in SHIPPED_SHA256.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f'{root / name} does not match the recorded sha256')
    return root


def named_copies(source, folder):
    """Copies of the shipped inputs with x1..xN renamed to their times (`phoskintime convert-times`), values kept."""
    for name, times in (('input1', MS_TIMES), ('input3', RNA_TIMES), ('input4', None)):
        frame = pd.read_csv(source / f'{name}.csv')
        if times is not None:
            frame = frame.rename(columns={f'x{i}': f'{t:g}' for i, t in enumerate(times, 1)})
        frame.to_csv(folder / f'{name}.csv', index=False)
    return folder


def at_rna_times(values, ms_times, rna_times, alignment):
    values = np.asarray(values, dtype=float)
    if alignment == 'legacy_position':
        return values[len(values) - len(rna_times):] if len(values) >= 14 else values
    ms = list(map(float, ms_times))
    out = []
    for t in rna_times:
        if float(t) in ms:
            out.append(values[ms.index(float(t))])
        else:
            out.append(float(PchipInterpolator(np.asarray(ms), values)(float(t))))
    return np.asarray(out)


def rebuild_estimated(input1, input3, alpha, beta, ms_times=MS_TIMES, rna_times=RNA_TIMES, alignment='by_time'):
    raw = input1.copy()
    raw['Psite'] = raw['Psite'].fillna('').astype(str).str.strip()
    cols = [c for c in raw.columns if c not in ('GeneID', 'Psite')]
    rna = input3.set_index('GeneID')
    rna = rna[[c for c in rna.columns]]
    beta = beta.copy()
    beta['PSite'] = beta['PSite'].fillna('').astype(str).str.strip()

    def row(tf, site):
        hit = raw[(raw.GeneID == tf) & (raw.Psite == site)]
        assert len(hit) == 1, (tf, site)
        return at_rna_times(hit[cols].to_numpy(float)[0], ms_times, rna_times, alignment)

    def first_site(tf):
        hit = raw[(raw.GeneID == tf) & raw.Psite.str.match(r'^[STY]_')]
        return at_rna_times(hit[cols].to_numpy(float)[0], ms_times, rna_times, alignment)

    activity = {}
    for tf, group in beta.groupby('TF', sort=False):
        total = np.zeros(len(rna_times))
        for b in group.itertuples(index=False):
            if b.PSite == '':
                source = getattr(b, 'Source', 'first_site')
                x = (row(tf, '') if source == 'protein' else rna.loc[tf].to_numpy(float) if source == 'mrna'
                     else first_site(tf))
            else:
                x = row(tf, b.PSite)
            total = total + b.Value * x
        activity[tf] = total
    out = {}
    for gene, group in alpha.groupby('mRNA', sort=False):
        out[gene] = np.clip(sum(a.Value * activity[a.TF] for a in group.itertuples(index=False)), 0.0, None)
    return out
