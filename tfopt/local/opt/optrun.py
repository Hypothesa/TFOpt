"""Local solvers with explicit feasibility and convergence reporting.

scipy-slsqp (default; SciPy SLSQP driver, exact constraints, analytic JAX gradients; tfopt.local.opt.slsqp) and the
JAXopt methods (lbfgsb, projected-gradient, non-negative, unconstrained), which are approximate: when
several regulators have similar series the problem is ill-conditioned, and they may stop before the optimum.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter
import warnings
import numpy as np
import jax
import jax.numpy as jnp
import jaxopt
from tfopt.local.objfn.minfn import objective_wrapper, PREDICTION_TRANSFORMS
from tfopt.local.optcon.feasibility import ParameterGeometry


def _get_constraint_violation(res):
    return float(getattr(res, 'constr_violation', np.inf))


ACCEPTANCE_TOL = 1e-10

#: Method names (as KinOpt): scipy-slsqp keeps the constraints exactly with SciPy SLSQP and analytic JAX gradients;
#: the JAXopt methods enforce them exactly by projection or parameterisation but are approximate (not converged at
#: tol 1e-7) for ill-conditioned problems.
METHODS = ('scipy-slsqp', 'lbfgsb', 'projected-gradient', 'non-negative', 'unconstrained')


def _is_accepted(res, acceptance_tol=ACCEPTANCE_TOL):
    """Accepted start: success = True, measured constraint residual <= acceptance_tol, and the KKT verdict passes
    when it was computed (DECISIONS_T6, fourth and seventh blocks)."""
    violation = _get_constraint_violation(res)
    return (bool(getattr(res, 'success', False)) and np.isfinite(violation) and violation <= acceptance_tol
            and bool(getattr(res, 'kkt_passed', True)))


def _result_sort_key(res, acceptance_tol=ACCEPTANCE_TOL):
    """Accepted starts first, ranked by objective; then the rest (feasible first, success, quality)."""
    accepted = _is_accepted(res, acceptance_tol)
    feasible = bool(getattr(res, 'feasible', _get_constraint_violation(res) <= 1e-8))
    violation = _get_constraint_violation(res)
    objective = float(res.fun) if np.isfinite(res.fun) else np.inf
    quality = (objective, violation) if feasible else (violation, objective)
    return (not accepted, not feasible, not bool(getattr(res,'success',False)), *quality,
            float(getattr(res,'runtime_s',np.inf)))


def _clip_to_bounds(x,bounds):
    lo,hi=np.asarray(bounds).T
    return np.clip(x,lo,hi)


def generate_multistart_x0(x0,bounds,n_starts,seed=0,jitter_frac=.05,p_random=.3,*,geometry=None):
    if n_starts < 1:
        raise ValueError('n_starts must be positive')
    rng=np.random.default_rng(seed)
    lo,hi=np.asarray(bounds).T
    starts=[_clip_to_bounds(np.asarray(x0,dtype=float).copy(),bounds)]
    for _ in range(1,n_starts):
        value=rng.uniform(lo,hi) if rng.random()<p_random else x0+rng.normal(0,jitter_frac,len(x0))*(hi-lo)
        starts.append(_clip_to_bounds(value,bounds))
    if geometry is not None:
        starts=[np.asarray(geometry.project(jnp.asarray(value))) for value in starts]
    return starts


@dataclass(frozen=True)
class MultiStartConfig:
    n_starts: int = 4
    n_jobs: int = 1
    seed: int = 0
    jitter_frac: float = .05
    p_random: float = .3
    backend: str = 'sequential'
    prefer: str = 'threads'
    method: str = 'lbfgsb'
    maxiter: int = 1000
    tol: float = 1e-7
    feasibility_tol: float = 1e-8
    allow_nonsmooth: bool = False
    acceptance_tol: float = ACCEPTANCE_TOL
    prediction_transform: str = 'clip'
    threads_per_worker: int = 1
    #: The optional penalties (``tfopt.local.objfn.penalties.build_penalties``); None: none.
    penalties: object = None


def multistart_config(settings, **overrides):
    """MultiStartConfig from configuration settings. ``jitter_scale`` (KinOpt's name) is accepted for ``jitter_frac``;
    giving both is ambiguous and rejected."""
    settings = dict(settings)
    if 'jitter_scale' in settings:
        if 'jitter_frac' in settings and settings['jitter_frac'] != settings['jitter_scale']:
            raise ValueError('Set either jitter_scale or jitter_frac, not both')
        settings['jitter_frac'] = settings.pop('jitter_scale')
    values = {k: settings[k] for k in MultiStartConfig.__dataclass_fields__ if k in settings}
    return MultiStartConfig(**{**values, **overrides})


class _Engine:
    def __init__(self,bounds,lin_cons,args,method,maxiter,tol,feasibility_tol,allow_nonsmooth,prediction_transform='clip',
                 penalties=None):
        if prediction_transform not in PREDICTION_TRANSFORMS:
            raise ValueError(f'Unknown prediction_transform {prediction_transform!r}; choose from {PREDICTION_TRANSFORMS}')
        self.prediction_transform=prediction_transform
        expression,regs,protein,sites,n_reg,T,n_genes,starts,counts,loss=args
        if loss not in range(7):
            raise ValueError('loss_type must be 0..6')
        aliases={'l-bfgs-b':'lbfgsb','projectedgradient':'projected-gradient','lbfgs':'unconstrained'}
        self.method=aliases.get(method.lower(),method.lower())
        if self.method not in METHODS:
            raise ValueError(f'Unsupported method {method!r}; use scipy-slsqp (exact constraints), lbfgsb, '
                             'projected-gradient, non-negative or unconstrained. SLSQP/trust-constr have no silent '
                             'substitution: the SciPy SLSQP driver is named scipy-slsqp.')
        if loss in (1,5) and self.method in ('lbfgsb','unconstrained'):
            if not allow_nonsmooth:
                raise ValueError('MAE/L1 is nonsmooth: use projected-gradient or explicitly set allow_nonsmooth=true for quasi-Newton limitations')
            warnings.warn('Quasi-Newton method on nonsmooth MAE/L1; convergence is not guaranteed',RuntimeWarning)
        bounds=np.asarray(bounds,dtype=float).copy()
        if self.method=='non-negative':
            bounds[:,0]=np.maximum(bounds[:,0],0)
        self.geometry=ParameterGeometry(bounds,regs,starts,counts,n_genes,n_reg,lin_cons)
        self.tol,self.feasibility_tol,self.maxiter=tol,feasibility_tol,maxiter
        self.fun=lambda x: objective_wrapper(x,*args,prediction_transform=prediction_transform,penalties=penalties)
        def original_stationarity(x):
            gradient = jax.grad(self.fun)(x)
            residual = x - self.geometry.project(x - gradient)
            return jnp.max(jnp.abs(residual)), jnp.all(jnp.isfinite(gradient))
        self.original_stationarity = jax.jit(original_stationarity)
        if self.method=='lbfgsb':
            self.solver=jaxopt.LBFGSB(fun=lambda z:self.fun(self.geometry.decode(z)),maxiter=maxiter,tol=tol)
            # A collapsed stick can hide feasible descent directions from LBFGSB.
            # Refine when box convergence is not confirmed in original parameters.
            self.refinement_solver = jaxopt.ProjectedGradient(
                fun=self.fun, projection=self.geometry.project,
                maxiter=maxiter, tol=tol, acceleration=False,
            )
        elif self.method in ('projected-gradient','non-negative'):
            self.solver=jaxopt.ProjectedGradient(fun=self.fun,projection=self.geometry.project,maxiter=maxiter,tol=tol,acceleration=False)
        elif self.method=='scipy-slsqp':
            self.solver=None  # SciPy SLSQP driver (tfopt.local.opt.slsqp); exact constraints, analytic gradients
        else:
            self.solver=jaxopt.LBFGS(fun=self.fun,maxiter=maxiter,tol=tol)

    def run(self,x0):
        begin=perf_counter();geom=self.geometry
        scipy_message=None
        if self.method=='scipy-slsqp':
            from tfopt.local.opt.slsqp import run_scipy_slsqp
            # The start is used as given (multistart starts are already projected; SLSQP handles feasibility itself).
            # Re-projecting a projected point moves coordinates by 1 ulp, which changes SLSQP's end point.
            out=run_scipy_slsqp(self.fun,geom,np.asarray(x0,dtype=float),tol=self.tol,maxiter=self.maxiter)
            x=jnp.asarray(out['x']);nit=out['nit'];failed=False;scipy_message=out['message']
            error=0. if out['success'] else np.inf   # SLSQP's own termination test (ftol = tol)
        elif self.method=='lbfgsb' and geom.dimension==0:
            x=geom.decode(jnp.empty(0));error=0.;nit=0;failed=False
        else:
            if self.method=='lbfgsb':
                initial=jnp.asarray(geom.encode(x0))
                step=self.solver.run(initial,bounds=(jnp.zeros_like(initial),jnp.ones_like(initial)))
                x=geom.decode(step.params)
            elif self.method in ('projected-gradient','non-negative'):
                step=self.solver.run(geom.project(jnp.asarray(x0)))
                x=step.params
            else:
                step=self.solver.run(jnp.asarray(x0,dtype=jnp.float64));x=step.params
            error=float(step.state.error);nit=int(step.state.iter_num)
            failed=bool(getattr(step.state,'failed_linesearch',False))
        projected_error, finite_gradient = self.original_stationarity(jnp.asarray(x))
        projected_error, finite_gradient = float(projected_error), bool(finite_gradient)
        refinement_method, refinement_nit = None, 0
        solver_converged = np.isfinite(error) and error <= self.tol and not failed
        if (self.method == 'lbfgsb' and solver_converged and finite_gradient
                and np.isfinite(float(self.fun(x))) and projected_error > self.tol):
            step = self.refinement_solver.run(jnp.asarray(x))
            x = step.params
            refinement_method = 'projected-gradient'
            refinement_nit = int(step.state.iter_num)
            nit += refinement_nit
            error = float(step.state.error)
            failed = bool(getattr(step.state, 'failed_linesearch', False))
            projected_error, finite_gradient = self.original_stationarity(x)
            projected_error, finite_gradient = float(projected_error), bool(finite_gradient)
        x=np.asarray(x);fun=float(self.fun(x));violation=geom.violation(x)
        feasible=violation<=self.feasibility_tol
        converged=np.isfinite(error) and error<=self.tol and not failed
        if self.method == 'lbfgsb':
            converged = converged and finite_gradient and projected_error <= self.tol
        final_error = (float(np.maximum(error, projected_error)) if self.method == 'lbfgsb'
                       else projected_error if self.method == 'scipy-slsqp' else error)
        success=bool(np.isfinite(fun) and converged and feasible)
        message = 'Converged and feasible'
        if scipy_message is not None:
            message += f' (SLSQP: {scipy_message})'
        if refinement_method is not None:
            message += ' after projected-gradient refinement'
        if not success:
            message = (f'converged={converged}, feasible={feasible}, '
                       f'projected_gradient_inf={projected_error}, failed_linesearch={failed}')
            if refinement_method is not None:
                message += '; projected-gradient refinement did not establish convergence'
            if scipy_message is not None:
                message += f'; SLSQP: {scipy_message}'
        return SimpleNamespace(x=x,fun=fun,success=success,status=0 if success else 1,
            message=message, nit=nit,constr_violation=violation,final_error=final_error,feasible=feasible,
            solver_error=error, projected_gradient_inf=projected_error, finite_gradient=finite_gradient,
            refinement_method=refinement_method, refinement_nit=refinement_nit,
            runtime_s=perf_counter()-begin,method=self.method,penalized_fun=fun,constraint_penalty=0.,
            prediction_transform=self.prediction_transform)


def run_optimizer(x0,bounds,lin_cons,expression_matrix,regulators,tf_protein_matrix,psite_tensor,n_reg,T_use,
                  n_genes,beta_start_indices,num_psites,loss_type,*,method='lbfgsb',maxiter=1000,tol=1e-7,
                  feasibility_tol=1e-8,allow_nonsmooth=False,prediction_transform='clip',_engine=None,penalties=None):
    args=(expression_matrix,regulators,tf_protein_matrix,psite_tensor,n_reg,T_use,n_genes,beta_start_indices,num_psites,loss_type)
    engine=_engine or _Engine(bounds,lin_cons,args,method,maxiter,tol,feasibility_tol,allow_nonsmooth,prediction_transform,
                              penalties)
    return engine.run(x0)


def run_optimizer_multistart(x0,bounds,lin_cons,expression_matrix,regulators,tf_protein_matrix,psite_tensor,
                            n_reg,T_use,n_genes,beta_start_indices,num_psites,loss_type,run_optimizer_func=run_optimizer,
                            cfg=None,polish=True,progress=None):
    """Multistart over cfg.n_starts starting points (see MultiStartConfig); ``progress(done, total, result)`` is
    called after each start (not for the polish run)."""
    cfg=cfg or MultiStartConfig()
    if cfg.penalties is not None and run_optimizer_func is not run_optimizer:
        raise ValueError('cfg.penalties needs the built-in run_optimizer (a custom run_optimizer_func would fit '
                         'without them)')
    args=(expression_matrix,regulators,tf_protein_matrix,psite_tensor,n_reg,T_use,n_genes,beta_start_indices,num_psites,loss_type)
    engine=_Engine(bounds,lin_cons,args,cfg.method,cfg.maxiter,cfg.tol,cfg.feasibility_tol,cfg.allow_nonsmooth,
                   cfg.prediction_transform,cfg.penalties)
    starts=generate_multistart_x0(x0,bounds,cfg.n_starts,cfg.seed,cfg.jitter_frac,cfg.p_random,geometry=engine.geometry)
    # Reuse one solver/JIT closure and avoid CPU-process JAX oversubscription.
    def solve(value):
        if run_optimizer_func is run_optimizer:
            return run_optimizer_func(value,bounds,lin_cons,*args,_engine=engine)
        return run_optimizer_func(value,bounds,lin_cons,*args)

    parallel = cfg.n_jobs != 1 and run_optimizer_func is run_optimizer
    payload = (bounds,lin_cons,args,cfg.method,cfg.maxiter,cfg.tol,cfg.feasibility_tol,cfg.allow_nonsmooth,
               cfg.prediction_transform,cfg.penalties)

    def solve_all(values, report=None):
        # Parallel worker processes (spawned, thread-limited) or sequential in this process; input order is kept.
        if parallel:
            from tfopt.local.opt.workers import solve_parallel
            return solve_parallel(payload, values, cfg.n_jobs, cfg.threads_per_worker, report)
        out = []
        for value in values:
            out.append(solve(value))
            if report is not None:
                report(len(out), len(values), out[-1])
        return out
    key=lambda res: _result_sort_key(res, cfg.acceptance_tol)
    from tfopt.optimality.kkt_diagnostics import kkt_report, summary_columns

    def kkt(result):
        # I5 (#13): KKT residuals and verdict of every start, from the engine's objective and geometry.
        if np.all(np.isfinite(np.asarray(result.x, dtype=float))):
            for name, value in summary_columns(kkt_report(result.x, engine.fun, engine.geometry)).items():
                setattr(result, name, value)

    results=[]
    for i,(value,result) in enumerate(zip(starts,solve_all(starts,progress))):
        result.start_id=i;result.start_x0=value;result.seed=cfg.seed+i
        kkt(result)
        result.accepted=_is_accepted(result, cfg.acceptance_tol)
        results.append(result)
    results.sort(key=key)
    best=results[0]
    if polish:
        candidate=solve_all([best.x])[0]
        candidate.start_id=best.start_id;candidate.seed=best.seed;candidate.start_x0=best.x
        kkt(candidate)
        candidate.accepted=_is_accepted(candidate, cfg.acceptance_tol)
        best=min((best,candidate),key=key)
    if not getattr(best, 'accepted', False):
        # As KinOpt 0.11.0 (select_start): say so, then the earlier ranking has selected the start.
        import logging
        logging.getLogger('tfopt').warning(
            f'No start passed the acceptance rule (converged, residuals <= {cfg.acceptance_tol:g}, KKT conditions '
            'passed); selecting by the objective among the feasible starts.')
    return best,results
