"""scipy-slsqp (DECISIONS_T6, seventh block, item 1) and parallel starts (item 2).

SciPy SLSQP is TFOpt's exact-constraint driver, as in KinOpt: exact linear equalities and bounds, analytic JAX
gradients for the objective and the constraints (never finite differences), tol 1e-10.
"""
import numpy as np
import pytest

from tests.t6_reference import MS_TIMES, RNA_TIMES, shipped_data_dir

SHIPPED = shipped_data_dir()


def test_known_optimum_exact_constraints_and_kkt(problem):
    """The toy problem's known optimum (truth.json, MSE 0) is found; residuals ≤ 1e-10; KKT passes."""
    from tfopt.local.opt.optrun import run_optimizer
    from tfopt.optimality.kkt_diagnostics import kkt_report
    p = problem
    res = run_optimizer(p['x0'], p['bounds'], p['cons'], *p['args'], method='scipy-slsqp', tol=1e-10, maxiter=20000)
    assert res.success and res.method == 'scipy-slsqp', res.message
    assert res.fun < 1e-12 and res.constr_violation <= 1e-10
    lo, hi = np.asarray(p['bounds']).T
    assert max(np.max(lo - res.x), np.max(res.x - hi)) <= 1e-10
    ng, nr = p['args'][6], p['args'][4]
    truth = {'G3': [.3, .7], 'G4': [.2, .3, .5]}
    alpha = res.x[:ng * nr].reshape(ng, nr)
    np.testing.assert_allclose(alpha[3, :2], truth['G3'], atol=1e-5)  # |Δα| ~ sqrt(objective)
    np.testing.assert_allclose(alpha[4, :3], truth['G4'], atol=1e-5)
    from tfopt.local.objfn.minfn import objective_wrapper
    assert kkt_report(res.x, lambda x: objective_wrapper(x, *p['args']), p['geometry']).passed


def test_no_finite_differences(problem, monkeypatch):
    import scipy.optimize
    from tfopt.local.opt import slsqp
    seen = {}
    real = scipy.optimize.minimize

    def spy(fun, x0, **kw):
        seen.update(kw)
        return real(fun, x0, **kw)
    monkeypatch.setattr(slsqp, 'minimize', spy)
    from tfopt.local.opt.optrun import run_optimizer
    p = problem
    run_optimizer(p['x0'], p['bounds'], p['cons'], *p['args'], method='scipy-slsqp', tol=1e-10, maxiter=50)
    assert seen['method'] == 'SLSQP' and seen['jac'] is True
    assert all(callable(c['jac']) for c in seen['constraints']) and seen['options']['ftol'] == 1e-10


def test_method_names(problem):
    from tfopt.local.opt.optrun import run_optimizer
    p = problem
    for name in ('SLSQP', 'slsqp', 'trust-constr'):     # no silent substitution
        with pytest.raises(ValueError, match='scipy-slsqp'):
            run_optimizer(p['x0'], p['bounds'], p['cons'], *p['args'], method=name)


def test_acceptance_includes_kkt():
    from types import SimpleNamespace
    from tfopt.local.opt.optrun import _is_accepted
    ok = SimpleNamespace(success=True, constr_violation=1e-12, kkt_passed=True)
    assert _is_accepted(ok)
    assert not _is_accepted(SimpleNamespace(success=True, constr_violation=1e-12, kkt_passed=False))
    assert not _is_accepted(SimpleNamespace(success=True, constr_violation=1e-9, kkt_passed=True))


def test_parallel_starts_bit_identical_to_sequential(problem):
    # Bit-identical when the sequential run uses as many BLAS threads as each worker (threads_per_worker = 1): with
    # more threads, a multithreaded BLAS (pip's scipy-openblas) can change the last bits of a sum.
    threadpoolctl = pytest.importorskip('threadpoolctl')
    from tfopt.local.opt.optrun import run_optimizer_multistart, MultiStartConfig
    p = problem
    out = {}
    for jobs in (1, 2):
        cfg = MultiStartConfig(n_starts=2, seed=5, jitter_frac=0.10, method='scipy-slsqp', tol=1e-10, maxiter=20000,
                               n_jobs=jobs)
        with threadpoolctl.threadpool_limits(limits=1):
            best, rows = run_optimizer_multistart(p['x0'], p['bounds'], p['cons'], *p['args'], cfg=cfg)
        out[jobs] = (best, {r.start_id: r for r in rows})
    for i in (0, 1):
        a, b = out[1][1][i], out[2][1][i]
        np.testing.assert_array_equal(a.x, b.x)
        assert a.fun == b.fun and a.nit == b.nit and a.seed == b.seed == 5 + i and a.accepted == b.accepted
    np.testing.assert_array_equal(out[1][0].x, out[2][0].x)


def test_default_config_is_standardised_with_kinopt():
    import tomllib
    from pathlib import Path
    from tfopt.local.opt.optrun import multistart_config
    raw = tomllib.loads((Path(__file__).resolve().parents[1] / 'config.toml').read_text())
    local = {**raw['tfopt'], **raw['tfopt']['modes']['local']}
    cfg = multistart_config(local)
    assert cfg.method == 'scipy-slsqp' and cfg.n_starts == 64 and cfg.jitter_frac == 0.10 and cfg.tol == 1e-10
    assert 'start_seed' in raw['tfopt'] and 'n_jobs' in local
    assert multistart_config({'jitter_frac': .3}).jitter_frac == .3            # old name still accepted
    with pytest.raises(ValueError):
        multistart_config({'jitter_frac': .3, 'jitter_scale': .1})            # ambiguous


@pytest.mark.skipif(SHIPPED is None, reason='TFOPT_T6_DATA not set')
def test_shipped_start0_reproduces_probe():
    """Start 0 of the control configuration reproduces the decision probe (objective 0.0087057, within 1e-8)."""
    from tfopt.local.optcon.filter import load_and_filter_data, prepare_data
    from tfopt.local.utils.params import get_optimization_parameters
    from tfopt.local.opt.optrun import MultiStartConfig, _Engine, generate_multistart_x0, run_optimizer
    data = load_and_filter_data(input1=SHIPPED / 'input1.csv', input3=SHIPPED / 'input3.csv',
                                input4=SHIPPED / 'input4.csv', source='legacy_first_site', alignment='legacy_position',
                                ms_time_points=MS_TIMES, rna_time_points=RNA_TIMES)
    genes, expr, _, tfs, protein, sites, labels, tcols, reg_map = data
    (obs, regs, prot, ps, nreg, _, plabels, counts), T = prepare_data(genes, expr, tfs, protein, sites, labels, tcols,
                                                                        reg_map)
    x0, na, starts, bounds, _, ng, _, counts, cons, T = get_optimization_parameters(
        obs, prot, nreg, T, plabels, counts, -4., 4., regulators=regs, seed=0)
    args = (obs, regs, prot, ps, nreg, T, ng, starts, counts, 5)
    geometry = _Engine(bounds, cons, args, 'projected-gradient', 1000, 1e-7, 1e-8, True).geometry
    x_start = generate_multistart_x0(x0, bounds, 64, 123, 0.10, 0.3, geometry=geometry)[0]
    res = run_optimizer(x_start, bounds, cons, *args, method='scipy-slsqp', tol=1e-10, maxiter=100000)
    assert res.success and res.constr_violation <= 1e-10
    assert abs(res.fun - 0.008705699387) <= 1e-8, res.fun
