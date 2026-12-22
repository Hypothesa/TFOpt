"""I2 (issue #10): prediction_transform = "clip" (default) | "none" | "softplus", as KinOpt 0.11.

Applied identically in the objective and in Estimated, recorded in the workbook and diagnostics.json.
"""
import numpy as np
import jax.numpy as jnp
import pandas as pd
import pytest
# The RNA grid comes from the configuration (TFOpt has no built-in time grid): the toy config's grid.
TIMES=[0,5,10,20,40,60,90,120,180]  # the toy files' own column names (min)


def test_transforms_and_default():
    from tfopt.local.objfn.minfn import PREDICTION_TRANSFORMS, apply_prediction_transform
    assert PREDICTION_TRANSFORMS == ('clip', 'none', 'softplus')
    p = jnp.array([-800., -1., 0., 2., 800.])
    np.testing.assert_array_equal(apply_prediction_transform(p), jnp.clip(p, 0., None))
    np.testing.assert_array_equal(apply_prediction_transform(p, 'none'), p)
    np.testing.assert_allclose(apply_prediction_transform(p, 'softplus'), np.logaddexp(0., np.asarray(p)), rtol=0, atol=0)
    assert np.isfinite(np.asarray(apply_prediction_transform(p, 'softplus'))).all()
    with pytest.raises(ValueError):
        apply_prediction_transform(p, 'relu')


def test_default_objective_unchanged_and_transform_applied_identically(problem):
    from tfopt.local.objfn.minfn import compute_predictions, objective_, apply_prediction_transform
    obs, regs, prot, ps, nreg, T, ng, starts, counts, _ = problem['args']
    x = np.asarray(problem['geometry'].decode(np.random.default_rng(2).uniform(0, 1, problem['geometry'].dimension)))
    x = x.copy(); x[ng * nreg:] *= 3.0                      # push some predictions below zero
    raw = compute_predictions(x, regs, prot, ps, nreg, T, ng, starts, counts, prediction_transform='none')
    assert np.min(raw) < 0
    for t in ('clip', 'none', 'softplus'):
        pred = compute_predictions(x, regs, prot, ps, nreg, T, ng, starts, counts, prediction_transform=t)
        np.testing.assert_array_equal(pred, apply_prediction_transform(raw, t))
        f = objective_(x, obs, regs, prot, ps, nreg, T, ng, starts, counts, 0, prediction_transform=t)
        assert float(f) == pytest.approx(float(np.mean((obs - np.asarray(pred)) ** 2)), rel=1e-14, abs=0)
    default = objective_(x, obs, regs, prot, ps, nreg, T, ng, starts, counts, 5)
    np.testing.assert_array_equal(default, objective_(x, obs, regs, prot, ps, nreg, T, ng, starts, counts, 5,
                                                      prediction_transform='clip'))


def test_optimizer_uses_the_transform(problem):
    from tfopt.local.opt.optrun import run_optimizer, MultiStartConfig
    from tfopt.local.objfn.minfn import objective_wrapper
    p = problem
    res = run_optimizer(p['x0'], p['bounds'], p['cons'], *p['args'], method='projected-gradient', maxiter=5,
                        prediction_transform='softplus')
    assert res.fun == pytest.approx(float(objective_wrapper(res.x, *p['args'], prediction_transform='softplus')))
    assert MultiStartConfig().prediction_transform == 'clip'
    with pytest.raises(ValueError):
        run_optimizer(p['x0'], p['bounds'], p['cons'], *p['args'], prediction_transform='bogus')


def test_config_and_cli(monkeypatch):
    from tfopt.local.config import constants
    assert constants.PREDICTION_TRANSFORM == 'clip'
    monkeypatch.setattr('sys.argv', ['tfopt', '--prediction_transform', 'softplus'])
    assert constants.parse_args(return_all=True)['prediction_transform'] == 'softplus'
    monkeypatch.setattr('sys.argv', ['tfopt'])
    assert len(constants.parse_args()) == 3                 # public signature unchanged
    monkeypatch.setattr('sys.argv', ['tfopt', '--prediction_transform', 'relu'])
    with pytest.raises(SystemExit):
        constants.parse_args()


def test_workbook_records_transform_and_analysis_follows_it(workbook_file):
    from tfopt.fitanalysis.workbook import load_workbook
    from tfopt.fitanalysis.regulatory import analyze
    from pathlib import Path
    path, _ = workbook_file
    sheets = pd.read_excel(path, sheet_name=None)
    metrics = sheets['Optimization Results'].set_index('Metric').Value
    assert metrics['Prediction transform'] == 'clip'
    raw = Path(__file__).resolve().parents[1] / 'notebooks/data/input1.csv'
    beta = sheets['Beta Values']; beta.loc[beta.TF.eq('Z9ZZF1'), 'Value'] = [-1., 2.]
    neg = pd.read_csv(raw); neg.loc[neg.GeneID.eq('Z9ZZF1') & neg.Psite.isna(), neg.columns[2:]] = 5.
    neg.loc[neg.GeneID.eq('Z9ZZF1') & neg.Psite.eq('S_1'), neg.columns[2:]] = 0.   # Z9ZZF1 activity = -5
    sheets['Beta Values'] = beta
    clip = analyze(load_workbook(sheets,TIMES), neg)
    sheets['Optimization Results'] = sheets['Optimization Results'].replace({'clip': 'none'})
    none = analyze(load_workbook(sheets,TIMES), neg)
    assert (none.targets['Z9ZZG1']['prediction'] < 0).all() and (clip.targets['Z9ZZG1']['prediction'] == 0).all()
