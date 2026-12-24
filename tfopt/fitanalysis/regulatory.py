"""TF-specific post-fit signal-flow analysis shared by dashboard and scripts.

The original model is attributed to Philomina Lillie Normann; subsequent implementation
and architectural improvements are attributed to Abhinav Mishra.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from .workbook import Workbook, legacy_signals, workbook_signals


def auc(values, times):
    return float(trapezoid(values, times))


def windows(n_time, n_early=3, n_late=3):
    """Non-overlapping, index-defined windows on the actual RNA grid."""
    if n_early < 0 or n_late < 0:
        raise ValueError('Window sizes must be nonnegative')
    early_end = min(n_early, n_time)
    late_start = max(early_end, n_time - n_late)
    return {'early': np.arange(early_end), 'middle': np.arange(early_end, late_start),
            'late': np.arange(late_start, n_time)}


def _transform(values, transform):
    """The workbook's prediction transform (I2), in NumPy: clip | none | softplus."""
    if transform == 'clip':
        return np.maximum(values, 0.)
    if transform == 'none':
        return values
    if transform == 'softplus':
        return np.logaddexp(0., values)
    raise ValueError(f'Unknown prediction transform {transform!r}')


def remove_regulator(contributions, alpha, index, renormalize=False, transform='clip', baseline=0.):
    """Fixed-parameter removal, not refitting; the final transform follows TFOpt (default clip). ``baseline``: the
    target's baseline share b, kept (the contributions are then (1 - b) alpha A)."""
    contributions = np.asarray(contributions, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    if contributions.ndim != 2 or len(alpha) != len(contributions) or not 0 <= index < len(alpha):
        raise ValueError('Invalid contribution matrix or regulator index')
    remaining = np.delete(contributions, index, axis=0).sum(axis=0)
    if renormalize:
        mass = np.delete(alpha, index).sum()
        remaining = remaining / mass if mass > 0 else np.zeros(contributions.shape[1])
    if baseline:
        remaining = baseline + remaining
    return _transform(remaining, transform)


def _frame(rows, columns):
    return pd.DataFrame(rows, columns=columns)


@dataclass
class Analysis:
    workbook: Workbook
    tables: dict
    effects: dict
    components: dict
    targets: dict
    warnings: list

    def write(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in self.tables.items():
            table.to_csv(out_dir / f'tfopt_{name}.csv', index=False)
        return out_dir


def analyze(workbook, input1=None, input3=None, *, lower_bound=-4., upper_bound=4.,
            bound_tol=1e-6, n_early=3, n_late=3, renormalize=False, ms_time_points=None, ms_alignment='by_time'):
    """Decompose signed signals; withhold reconstruction/KO for incomplete targets.

    AUCs use actual minutes. Dominance uses integrated absolute contributions,
    never signed cancellation; an all-zero signal has no dominant regulator.
    Delta AUC means baseline minus removal, after clipping in both cases.
    Signals follow the workbook's Beta "Source" column when present (T6; input1 series on ``ms_time_points``,
    default: the configured grid); older workbooks use the legacy loader rules.
    """
    if not np.isfinite([lower_bound, upper_bound, bound_tol]).all() or lower_bound > upper_bound or bound_tol < 0:
        raise ValueError('Finite ordered beta bounds and nonnegative tolerance are required')
    times = workbook.times
    n_time = len(times)
    win = windows(n_time, n_early, n_late)
    if 'Source' in workbook.beta.columns:
        if ms_time_points is None:
            from .workbook import analysis_config
            try:
                ms_time_points = analysis_config().get('ms_time_points')
            except OSError:
                ms_time_points = None
        vectors, source = workbook_signals(input1, workbook.beta, workbook.observed, times, input3,
                                           ms_time_points, ms_alignment)
    else:
        vectors, source = legacy_signals(input1, workbook.observed, n_time, input3)
    warnings = []
    if input1 is None:
        warnings.append('No input1 supplied: fitted signal reconstruction and knockout analysis are unavailable; workbook estimates remain available.')
    components, effects, effect_rows, component_rows, beta_rows = {}, {}, [], [], []
    for tf, group in workbook.beta.groupby('TF', sort=False):
        terms, term_rows = [], []
        complete = True
        for row in group.itertuples(index=False):
            site, beta = row.PSite, float(row.Value)
            values = vectors.get((tf, site))
            available = values is not None
            required_missing = not available and beta != 0.
            complete = complete and not required_missing
            # Only a mathematically zero coefficient permits a zero term without a signal.
            term = beta * values if available else np.zeros(n_time) if beta == 0 else np.full(n_time, np.nan)
            terms.append(term)
            at_bound = abs(beta-lower_bound) <= bound_tol or abs(beta-upper_bound) <= bound_tol
            beta_rows.append({'TF': tf, 'PSite': site, 'Value': beta, 'at_bound': at_bound,
                              'outside_bounds': beta < lower_bound-bound_tol or beta > upper_bound+bound_tol})
            record = {'TF': tf, 'PSite': site, 'component': 'protein' if site == '' else 'phosphosite',
                      'beta': beta, 'has_signal': available, 'required_missing': required_missing,
                      'source': source.get((tf, site), 'unavailable'),
                      'signed_auc': auc(term, times) if np.isfinite(term).all() else np.nan,
                      'absolute_auc': auc(np.abs(term), times) if np.isfinite(term).all() else np.nan}
            term_rows.append(record)
            component_rows.append(record)
        matrix = np.asarray(terms)
        components[tf] = {'labels': ['protein' if s == '' else s for s in group['PSite']], 'values': matrix}
        if complete:
            effects[tf] = matrix.sum(axis=0)
        else:
            missing = [r['PSite'] or 'protein' for r in term_rows if r['required_missing']]
            warnings.append(f'{tf}: unavailable required signals: {", ".join(missing)}')
        values = effects.get(tf)
        protein_terms = [term for term, site in zip(terms, group['PSite']) if site == '']
        site_terms = [term for term, site in zip(terms, group['PSite']) if site != '']
        effect_rows.append({'TF': tf, 'complete': complete, 'n_phosphosites': int((group['PSite'] != '').sum()),
                            'n_missing_signals': sum(r['required_missing'] for r in term_rows),
                            'protein_signed_auc': auc(protein_terms[0], times) if protein_terms else np.nan,
                            'phosphosite_signed_auc': auc(np.sum(site_terms, axis=0), times) if site_terms else 0.,
                            'effective_signed_auc': auc(values, times) if complete else np.nan,
                            'effective_absolute_auc': auc(np.abs(values), times) if complete else np.nan,
                            'effective_peak_abs': float(np.max(np.abs(values))) if complete else np.nan})
    for tf in set(workbook.alpha['TF']) - set(workbook.beta['TF']):
        warnings.append(f'{tf}: no fitted beta coefficients; reconstruction unavailable')
    beta_summary = _frame(beta_rows, ['TF', 'PSite', 'Value', 'at_bound', 'outside_bounds'])
    effect_summary = _frame(effect_rows, ['TF', 'complete', 'n_phosphosites', 'n_missing_signals',
        'protein_signed_auc', 'phosphosite_signed_auc', 'effective_signed_auc', 'effective_absolute_auc', 'effective_peak_abs'])
    component_summary = _frame(component_rows, ['TF', 'PSite', 'component', 'beta', 'has_signal', 'required_missing',
                                               'source', 'signed_auc', 'absolute_auc'])
    target_rows, edge_rows, ko_rows, fit_rows, alpha_rows = [], [], [], [], []
    targets = {}
    for gene in workbook.observed.index:
        observed = workbook.observed.loc[gene].to_numpy(dtype=float)
        estimated = workbook.estimated.loc[gene].to_numpy(dtype=float)
        finite = np.isfinite(observed).all() and np.isfinite(estimated).all()
        residual = observed-estimated
        fit_rows.append({'mRNA': gene, 'complete_fit_curve': finite,
                         'MSE': float(np.mean(residual**2)) if finite else np.nan,
                         'RMSE': float(np.sqrt(np.mean(residual**2))) if finite else np.nan,
                         'MAE': float(np.mean(np.abs(residual))) if finite else np.nan,
                         'observed_auc': auc(observed, times), 'estimated_auc': auc(estimated, times)})
        group = workbook.alpha[workbook.alpha['mRNA'] == gene]
        tfs = group['TF'].tolist()
        alpha = group['Value'].to_numpy(dtype=float)
        alpha_rows.append({'mRNA': gene, 'n_regulators': len(tfs), 'alpha_sum': alpha.sum(),
                           'n_zero_alpha': int((alpha == 0).sum()), 'alpha_max': alpha.max() if len(alpha) else np.nan})
        complete = bool(tfs) and all(tf in effects or a == 0 for tf, a in zip(tfs, alpha))
        b = float(workbook.baseline.get(gene, 0.)) if getattr(workbook, 'baseline', None) is not None else 0.
        contributions = np.stack([a*effects[tf] if tf in effects else np.zeros(n_time) if a == 0
                                  else np.full(n_time, np.nan) for tf, a in zip(tfs, alpha)]) if tfs else np.empty((0, n_time))
        if b:  # baseline_share: a TF contributes (1 - b) alpha A; the prediction is b + their sum
            contributions = (1. - b) * contributions
        signal = contributions.sum(axis=0)
        predicted = _transform(b + signal if b else signal, workbook.prediction_transform) if complete \
            else np.full(n_time, np.nan)
        targets[gene] = {'tfs': tfs, 'alpha': alpha, 'contributions': contributions, 'prediction': predicted,
                         'observed': observed, 'estimated': estimated, 'complete': complete}
        row = {'mRNA': gene, 'complete': complete, 'n_regulators': len(tfs),
               'reconstruction_max_error': float(np.max(np.abs(predicted-estimated))) if complete and np.isfinite(estimated).all() else np.nan}
        if complete and np.isfinite(estimated).all() and not np.allclose(predicted, estimated, atol=1e-6, rtol=1e-5):
            warnings.append(f'{gene}: reconstructed prediction differs from Estimated; check raw signals, alignment and configuration.')
        for label, indices in {'overall': np.arange(n_time), **win}.items():
            scores = np.full(len(tfs), np.nan)
            if complete and len(indices):
                scores = np.array([auc(np.abs(c[indices]), times[indices]) if len(indices)>1 else abs(c[indices[0]]) for c in contributions])
            total = scores.sum()
            if complete and len(indices) and total > 0:
                dominant = int(np.argmax(scores))
                row[f'dominant_{label}'] = tfs[dominant]
                row[f'dominant_{label}_share'] = float(scores[dominant]/total)
            else:
                row[f'dominant_{label}'], row[f'dominant_{label}_share'] = None, np.nan
        target_rows.append(row)
        for index, (tf, a, contribution) in enumerate(zip(tfs, alpha, contributions)):
            known = np.isfinite(contribution).all()
            entry = {'mRNA': gene, 'TF': tf, 'alpha': a, 'complete': known,
                'signed_auc': auc(contribution, times) if known else np.nan,
                'absolute_auc': auc(np.abs(contribution), times) if known else np.nan,
                'activating_auc': auc(np.maximum(contribution, 0.), times) if known else np.nan,
                'suppressing_auc': auc(np.minimum(contribution, 0.), times) if known else np.nan}
            for label, indices in win.items():
                entry[f'absolute_auc_{label}'] = auc(np.abs(contribution[indices]), times[indices]) if known and len(indices) else np.nan
                entry[f'signed_auc_{label}'] = auc(contribution[indices], times[indices]) if known and len(indices) else np.nan
            edge_rows.append(entry)
            knockout = remove_regulator(contributions, alpha, index, renormalize, workbook.prediction_transform, b) \
                if complete else np.full(n_time, np.nan)
            ko_rows.append({'mRNA': gene, 'TF': tf, 'complete': complete, 'renormalize_alpha': renormalize,
                'analysis': 'fixed-parameter removal; no refitting',
                'baseline_auc': auc(predicted, times), 'knockout_auc': auc(knockout, times),
                'delta_auc': auc(predicted-knockout, times),
                'delta_peak': float(np.max(predicted)-np.max(knockout)),
                'peak_effect': float(np.max(np.abs(predicted-knockout)))})
    target_columns = ['mRNA', 'complete', 'n_regulators', 'reconstruction_max_error']
    target_columns += [c for label in ['overall', *win] for c in (f'dominant_{label}', f'dominant_{label}_share')]
    target_summary = _frame(target_rows, target_columns)
    edges = _frame(edge_rows, ['mRNA', 'TF', 'alpha', 'complete', 'signed_auc', 'absolute_auc', 'activating_auc', 'suppressing_auc']
                   + [f'{kind}_auc_{label}' for label in win for kind in ['absolute','signed']])
    knockout = _frame(ko_rows, ['mRNA', 'TF', 'complete', 'renormalize_alpha', 'analysis', 'baseline_auc', 'knockout_auc', 'delta_auc', 'delta_peak', 'peak_effect'])
    load_rows = []
    for tf in dict.fromkeys([*workbook.beta['TF'], *workbook.alpha['TF']]):
        routed = edges[edges['TF'] == tf]
        beta = beta_summary[beta_summary['TF'] == tf]
        known = routed[routed['complete']]
        complete = bool(routed['complete'].all())
        load_row = {'TF': tf, 'n_targets': int((routed['alpha'] > 0).sum()),
            'n_complete_edges': len(known), 'complete': complete,
            'total_load_auc_abs': routed['absolute_auc'].sum() if complete else np.nan,
            'known_load_auc_abs': known['absolute_auc'].sum(),
            'activating_auc': routed['activating_auc'].sum() if complete else np.nan,
            'suppressing_auc': routed['suppressing_auc'].sum() if complete else np.nan,
            'frac_beta_at_bound': beta['at_bound'].mean() if len(beta) else np.nan}
        for label in win:
            load_row[f'absolute_auc_{label}'] = routed[f'absolute_auc_{label}'].sum(min_count=1) if complete and len(routed) else np.nan
        load_rows.append(load_row)
    loads = _frame(load_rows, ['TF', 'n_targets', 'n_complete_edges', 'complete', 'total_load_auc_abs',
                              'known_load_auc_abs', 'activating_auc', 'suppressing_auc', 'frac_beta_at_bound'] + [f'absolute_auc_{label}' for label in win])
    loads = loads.sort_values('total_load_auc_abs', ascending=False, na_position='last')
    tables = {'regulatory_effect_summary': effect_summary, 'protein_phosphosite_components': component_summary,
              'target_dominant_regulators': target_summary, 'regulatory_load': loads, 'knockout_effects': knockout,
              'edge_contributions': edges, 'beta_bound_pressure': beta_summary, 'alpha_summary': pd.DataFrame(alpha_rows),
              'fit_quality': pd.DataFrame(fit_rows)}
    return Analysis(workbook, tables, effects, components, targets, warnings)
