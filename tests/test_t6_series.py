"""T6 (TF base series) and T6c (time alignment) regression tests; see diagnostics_t6/DECISIONS_T6.md.

Tests marked "shipped" need the shipped data: set TFOPT_T6_DATA to a directory holding input1/3/4.csv and
tfopt_results.xlsx with the sha256s recorded in tests/t6_reference.py (otherwise they are skipped).
"""
import logging

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import PchipInterpolator

from tests.t6_reference import MS_TIMES, RNA_TIMES, named_copies, rebuild_estimated, shipped_data_dir

TOY_TIMES = [0, 5, 10, 20, 40, 60, 90, 120, 180]
SHIPPED = shipped_data_dir()
shipped = pytest.mark.skipif(SHIPPED is None, reason='TFOPT_T6_DATA not set')


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def series_log():
    handler = _Records()
    log = logging.getLogger('tfopt.series')
    level = log.level
    log.setLevel(logging.DEBUG)
    log.addHandler(handler)
    yield handler.messages
    log.removeHandler(handler)
    log.setLevel(level)


def _layout(tmp_path, ms=TOY_TIMES, rna=TOY_TIMES):
    """Real input1 layout: empty-Psite protein rows first, then the TF's sites."""
    n_cols, cols, rna_cols = len(ms), [f'{t:g}' for t in ms], [f'{t:g}' for t in rna]
    base = np.arange(n_cols, dtype=float)
    rows = [('TFA', '', 10 + base), ('TFA', 'S_1', 20 + base), ('TFA', 'T_2', 30 + base),   # protein + 2 sites
            ('TFB', 'S_5', 40 + base),                                                    # sites only, has mRNA
            ('TFC', '', 50 + base),                                                       # protein only
            ('TFE', 'Y_9', 60 + base)]                                                    # sites only, no mRNA
    input1 = pd.DataFrame([[g, p, *v] for g, p, v in rows], columns=['GeneID', 'Psite', *cols])
    input1.loc[input1.Psite == '', 'Psite'] = np.nan          # as pandas reads an empty CSV cell
    input3 = pd.DataFrame([['TFB', *(70 + np.arange(9.))], ['TFD', *(80 + np.arange(9.))], ['G1', *np.ones(9)]],
                          columns=['GeneID', *rna_cols])
    input4 = pd.DataFrame({'Source': ['TFA', 'TFB', 'TFC', 'TFD', 'TFE', 'TFX'], 'Target': ['G1'] * 6})
    for name, frame in [('input1.csv', input1), ('input3.csv', input3), ('input4.csv', input4)]:
        frame.to_csv(tmp_path / name, index=False)
    return tmp_path


# ---- T6: X_i selection -------------------------------------------------------------------------------------------

def test_loader_real_layout_uses_protein_row(tmp_path):
    """Empty-Psite rows are the protein series, not skipped; sites keep their own rows (fails on HEAD)."""
    from tfopt.local.utils.iodata import load_tf_protein_data
    d = _layout(tmp_path)
    tf_ids, protein, sites, labels, _ = load_tf_protein_data(
        d / 'input1.csv', expression_file=d / 'input3.csv', ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES)
    np.testing.assert_array_equal(protein['TFA'], 10 + np.arange(9.))
    assert labels['TFA'] == ['S_1', 'T_2']
    np.testing.assert_array_equal(sites['TFA'][0], 20 + np.arange(9.))
    np.testing.assert_array_equal(sites['TFA'][1], 30 + np.arange(9.))
    np.testing.assert_array_equal(protein['TFC'], 50 + np.arange(9.))
    assert sites['TFC'] == [] and labels['TFC'] == []


def test_loader_real_layout_existing_signature(tmp_path):
    """Same check through the unchanged public call (input3 and time grids from the configuration)."""
    from tfopt.local.utils.iodata import load_tf_protein_data
    d = _layout(tmp_path)
    tf_ids, protein, sites, labels, _ = load_tf_protein_data(d / 'input1.csv')
    np.testing.assert_array_equal(protein['TFA'], 10 + np.arange(9.))
    assert labels['TFA'] == ['S_1', 'T_2'] and 'TFC' in tf_ids


def test_series_selection(tmp_path):
    from processing.tfseries import build_tf_series
    d = _layout(tmp_path)
    s = build_tf_series(pd.read_csv(d / 'input1.csv'), pd.read_csv(d / 'input3.csv'),
                        ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES)
    assert s.sources == {'TFA': 'protein', 'TFC': 'protein', 'TFB': 'mrna', 'TFD': 'mrna', 'G1': 'mrna',
                         'TFE': 'Y_9'}
    np.testing.assert_array_equal(s.protein['TFB'], 70 + np.arange(9.))      # mRNA fallback
    assert s.labels['TFB'] == ['S_5']                                        # its own site kept
    np.testing.assert_array_equal(s.protein['TFE'], 60 + np.arange(9.))      # sites only: its site is the base series
    assert s.sites['TFE'] == [] and not s.excluded
    mrna = build_tf_series(pd.read_csv(d / 'input1.csv'), pd.read_csv(d / 'input3.csv'), source='mrna',
                           ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES)
    assert set(mrna.tf_ids) == {'TFB', 'TFD', 'G1'} and set(mrna.excluded) == {'TFA', 'TFC', 'TFE'}
    with pytest.raises(ValueError):
        build_tf_series(pd.read_csv(d / 'input1.csv'), pd.read_csv(d / 'input3.csv'), source='nonsense',
                        ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES)


def test_legacy_first_site_mode(tmp_path):
    from processing.tfseries import build_tf_series
    d = _layout(tmp_path)
    s = build_tf_series(pd.read_csv(d / 'input1.csv'), pd.read_csv(d / 'input3.csv'), source='legacy_first_site',
                        ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES, alignment='legacy_position')
    np.testing.assert_array_equal(s.protein['TFA'], 20 + np.arange(9.))     # first S/T/Y row
    assert s.labels['TFA'] == ['T_2'] and s.sources['TFA'] == 'first_site'
    assert 'TFC' not in s.sources                                             # protein-only TF: absent, as shipped


def test_filter_drops_edges_of_excluded_tf(tmp_path, series_log):
    from tfopt.local.optcon.filter import load_and_filter_data
    d = _layout(tmp_path)
    out = load_and_filter_data(input1=d / 'input1.csv', input3=d / 'input3.csv', input4=d / 'input4.csv',
                               ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES, with_sources=True)
    genes, *_, reg_map, sources = out
    assert genes == ['G1'] and reg_map['G1'] == ['TFA', 'TFB', 'TFC', 'TFD', 'TFE']
    assert sources == {'TFA': 'protein', 'TFB': 'mrna', 'TFC': 'protein', 'TFD': 'mrna', 'TFE': 'Y_9'}
    assert any('TFB' in m and 'mRNA' in m and 'fallback' in m for m in series_log)       # fallback logged
    assert any('TFE' in m and 'phosphosites alone' in m for m in series_log)
    assert any('TFX' in m and 'G1' in m and 'excluded' in m for m in series_log)         # no series: exclusion logged
    assert not any(m.startswith('TF TFA:') or m.startswith('TF TFC:') for m in series_log)


# ---- toy data -----------------------------------------------------------------------------------------------------

def test_toy_data_has_empty_psite_protein_rows(tmp_path, problem):
    from notebooks.data.generate import generate
    generate(tmp_path)
    for path in (tmp_path / 'input1.csv',
                 __import__('pathlib').Path(__file__).parents[1] / 'notebooks/data/input1.csv'):
        raw = pd.read_csv(path)
        assert raw.Psite.isna().sum() == 3 and not raw.Psite.fillna('').str.contains('protein').any()
        assert raw.groupby('GeneID').Psite.apply(lambda s: s.isna().iloc[0]).all()
    tfs, sources = problem['data'][3], problem['sources']
    assert all(sources[tf] == 'protein' for tf in tfs)


# ---- reference rebuild and the Source column ------------------------------------------------------------------------

def _random_fit_workbook(tmp_path, data, rng_seed=3, **loader):
    from tfopt.local.optcon.filter import prepare_data
    from tfopt.local.utils.params import get_optimization_parameters
    from tfopt.local.optcon.feasibility import ParameterGeometry
    from tfopt.local.objfn.minfn import compute_predictions
    from tfopt.local.utils.params import postprocess_results
    from tfopt.local.exporter.sheetutils import save_results_to_excel
    from types import SimpleNamespace
    genes, expr, _, tfs, protein, sites, labels, tcols, reg_map, sources = data
    arrays, T = prepare_data(genes, expr, tfs, protein, sites, labels, tcols, reg_map)
    obs, regs, prot, ps, nreg, _, plabels, counts = arrays
    x0, na, starts, bounds, _, ng, _, counts, cons, T = get_optimization_parameters(
        obs, prot, nreg, T, plabels, counts, -4, 4, regulators=regs)
    g = ParameterGeometry(bounds, regs, starts, counts, ng, nreg, cons)
    x = np.asarray(g.decode(np.random.default_rng(rng_seed).uniform(0, 1, g.dimension)))
    pred = np.asarray(compute_predictions(x, regs, prot, ps, nreg, T, ng, starts, counts))
    _, alpha, beta = postprocess_results(SimpleNamespace(x=x), na, ng, nreg, starts, counts, reg_map, genes, tfs, plabels)
    path = tmp_path / 'fit.xlsx'
    save_results_to_excel(genes, tfs, alpha, beta, plabels, obs, pred, 0., reg_map, filename=path, tf_sources=sources)
    return path, pred


def _check_rebuild(path, input1, input3, ms, rna, alignment):
    sheets = pd.read_excel(path, sheet_name=None)
    beta = sheets['Beta Values']
    assert 'Source' in beta.columns
    blank = beta.PSite.isna()
    assert set(beta.loc[blank, 'Source']) <= {'protein', 'mrna'} and beta.loc[~blank, 'Source'].eq('site').all()
    ref = rebuild_estimated(input1, input3, sheets['Alpha Values'], beta, ms, rna, alignment)
    est = sheets['Estimated'].set_index('mRNA')
    err = max(float(np.max(np.abs(ref[g] - est.loc[g].to_numpy(float)))) for g in est.index)
    assert err <= 1e-12, err
    return beta


def test_reference_rebuild_toy(tmp_path, problem):
    root = __import__('pathlib').Path(__file__).parents[1] / 'notebooks/data'
    path, _ = _random_fit_workbook(tmp_path, problem['data_with_sources'])
    beta = _check_rebuild(path, *(pd.read_csv(root / f'{n}.csv', float_precision='round_trip') for n in ('input1', 'input3')),
                          TOY_TIMES, TOY_TIMES, 'by_time')
    sources = problem['sources']
    for row in beta[beta.PSite.isna()].itertuples():
        assert row.Source == sources[row.TF]


@shipped
def test_reference_rebuild_shipped_inputs(tmp_path):
    from tfopt.local.optcon.filter import load_and_filter_data
    d = named_copies(SHIPPED, tmp_path)
    data = load_and_filter_data(input1=d / 'input1.csv', input3=d / 'input3.csv',
                                input4=d / 'input4.csv', ms_time_points=MS_TIMES, rna_time_points=RNA_TIMES,
                                with_sources=True)
    sources = data[-1]
    assert len(data[0]) == 16 and 'mrna' in sources.values() and 'protein' in sources.values()
    path, _ = _random_fit_workbook(tmp_path, data)
    _check_rebuild(path, pd.read_csv(d / 'input1.csv', float_precision='round_trip'),
                   pd.read_csv(d / 'input3.csv', float_precision='round_trip'),
                   MS_TIMES, RNA_TIMES, 'by_time')


@shipped
def test_legacy_first_site_reproduces_shipped_estimated(tmp_path):
    from tfopt.local.optcon.filter import load_and_filter_data, prepare_data
    from tfopt.local.objfn.minfn import compute_predictions
    d = named_copies(SHIPPED, tmp_path)
    data = load_and_filter_data(input1=d / 'input1.csv', input3=d / 'input3.csv',
                                input4=d / 'input4.csv', source='legacy_first_site', alignment='legacy_position',
                                ms_time_points=MS_TIMES, rna_time_points=RNA_TIMES, with_sources=True)
    genes, expr, _, tfs, protein, sites, labels, tcols, reg_map, _ = data
    arrays, T = prepare_data(genes, expr, tfs, protein, sites, labels, tcols, reg_map)
    obs, regs, prot, ps, nreg, _, plabels, counts = arrays
    book = pd.read_excel(SHIPPED / 'tfopt_results.xlsx', sheet_name=None)
    a = book['Alpha Values'].set_index(['mRNA', 'TF']).Value
    b = book['Beta Values'].assign(PSite=lambda f: f.PSite.fillna('')).set_index(['TF', 'PSite']).Value
    alpha = np.zeros((len(genes), nreg))
    for i, g in enumerate(genes):
        for j, tf in enumerate(reg_map[g]):
            alpha[i, j] = a[(g, tf)]
    beta = np.concatenate([[b[(tf, '')], *[b[(tf, s)] for s in labels[tf]]] for tf in tfs])
    starts = np.r_[0, np.cumsum(1 + counts)[:-1]]
    pred = np.asarray(compute_predictions(np.r_[alpha.ravel(), beta], regs, prot, ps, nreg, T, len(genes), starts, counts))
    est = book['Estimated'].set_index('mRNA').loc[genes].to_numpy(float)
    assert np.max(np.abs(pred - est)) <= 1e-12
    # Observed equals input3 up to xlsx storage of the shipped sheet (4.4e-16)
    np.testing.assert_allclose(obs, book['Observed'].set_index('mRNA').loc[genes].to_numpy(float), rtol=0, atol=1e-15)


# ---- T6c: time alignment --------------------------------------------------------------------------------------------

def test_positional_pairing_15_vs_16_is_detected():
    from processing.tfseries import ms_rna_pairing
    pairs = ms_rna_pairing(MS_TIMES, RNA_TIMES)
    bad = [(p['rna_time'], p['positional_ms_time']) for p in pairs if not p['equal']]
    assert bad == [(15.0, 16.0)]


def test_alignment_exact_points_and_pchip():
    from processing.tfseries import align_to_rna
    rng = np.random.default_rng(0)
    values = rng.uniform(0.5, 3.0, 14)
    out = align_to_rna(values, MS_TIMES, RNA_TIMES)
    for k, t in enumerate(RNA_TIMES):
        if t in MS_TIMES:
            assert out[k] == values[MS_TIMES.index(t)]                      # bit-identical
    assert out[2] == PchipInterpolator(np.asarray(MS_TIMES), values)(15.0)
    np.testing.assert_array_equal(align_to_rna(values, MS_TIMES, RNA_TIMES, 'legacy_position'), values[5:])
    with pytest.raises(ValueError):
        align_to_rna(values[:13], MS_TIMES, RNA_TIMES)


def test_legacy_position_alignment_warns(tmp_path, series_log):
    from processing.tfseries import build_tf_series
    d = _layout(tmp_path, MS_TIMES, RNA_TIMES)
    build_tf_series(pd.read_csv(d / 'input1.csv'), pd.read_csv(d / 'input3.csv'), ms_time_points=MS_TIMES,
                    rna_time_points=RNA_TIMES, alignment='legacy_position')
    assert any('15' in m and '16' in m for m in series_log)


# ---- I4: no silent fallbacks ----------------------------------------------------------------------------------------

def test_missing_base_series_raises_instead_of_zero_fill():
    from tfopt.local.optcon.construct import build_fixed_arrays
    expr = np.ones((1, 9))
    with pytest.raises(ValueError, match='TFX'):
        build_fixed_arrays(['G1'], expr, ['TFX'], {}, {'TFX': []}, {'TFX': []}, {'G1': ['TFX']})


def test_dropped_target_is_logged(tmp_path, series_log):
    from tfopt.local.optcon.filter import load_and_filter_data
    d = _layout(tmp_path)
    input3 = pd.read_csv(d / 'input3.csv')
    input3.loc[len(input3)] = ['G2', *np.ones(9)]
    input3.to_csv(d / 'input3.csv', index=False)
    input4 = pd.read_csv(d / 'input4.csv')
    input4.loc[len(input4)] = ['TFX', 'G2']                                   # G2's only TF has no series
    input4.to_csv(d / 'input4.csv', index=False)
    genes = load_and_filter_data(input1=d / 'input1.csv', input3=d / 'input3.csv', input4=d / 'input4.csv',
                                 ms_time_points=TOY_TIMES, rna_time_points=TOY_TIMES)[0]
    assert genes == ['G1']
    assert any('G2' in m and 'no regulator' in m for m in series_log)
