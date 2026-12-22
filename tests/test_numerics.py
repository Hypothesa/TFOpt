import json
from pathlib import Path
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from tfopt.local.objfn.minfn import objective_,compute_predictions,penalty_scale

@pytest.mark.parametrize('loss',range(7))
def test_original_numba_oracle(loss):
    d=json.loads((Path(__file__).parent/'fixtures/legacy_oracle.json').read_text())
    x,obs,regs,protein,sites,starts,counts=[np.asarray(d[k]) for k in ['x','observed','regulators','protein','sites','starts','counts']]
    args=(obs,regs,protein,sites,2,5,2,starts,counts,loss)
    # The original penalty (losses 5 and 6) was not scaled by the data
    expected=d['losses'][loss] if loss<5 else d['losses'][0]+(d['losses'][loss]-d['losses'][0])*float(np.mean(np.var(obs[:,:5],axis=1)))
    assert float(objective_(x,*args))==pytest.approx(expected,rel=1e-12)
    prediction=compute_predictions(x,regs,protein,sites,2,5,2,starts,counts)
    np.testing.assert_allclose(prediction,d['predictions'],atol=1e-12)
    assert prediction.dtype==jnp.float64 and jax.config.jax_enable_x64
    gradient=jax.jit(jax.grad(lambda v:objective_(v,*args)))(x)
    assert np.isfinite(gradient).all()
    eps=1e-6
    for i in [0,5,8]:
        delta=np.eye(len(x))[i]*eps
        finite=(float(objective_(x+delta,*args))-float(objective_(x-delta,*args)))/(2*eps)
        assert float(gradient[i])==pytest.approx(finite,abs=1e-6)


def test_clipping_and_padding(problem):
    obs,regs,prot,sites,nr,T,ng,starts,counts,_=problem['args']
    x=np.zeros_like(problem['x0']);x[:ng*nr]=1;x[ng*nr:]=-1
    pred=compute_predictions(x,regs,prot,sites,nr,T,ng,starts,counts)
    assert np.all(pred==0)
    assert float(objective_(x,*problem['args']))==pytest.approx(np.mean(obs**2))
    # Changing padded alpha weights must never affect predictions.
    x=problem['x0'].copy();before=compute_predictions(x,regs,prot,sites,nr,T,ng,starts,counts)
    x[:ng*nr].reshape(ng,nr)[regs<0]=100
    np.testing.assert_allclose(compute_predictions(x,regs,prot,sites,nr,T,ng,starts,counts),before)


def test_regularization(problem):
    args=list(problem['args']);x=problem['x0'];beta=x[args[6]*args[4]:]
    base=float(objective_(x,*args));scale=float(penalty_scale(args[0],args[5]))
    assert scale==pytest.approx(np.mean(np.var(np.asarray(args[0])[:,:args[5]],axis=1))) and scale>0
    for mode,expected in [(5,1e-6*(abs(beta).sum()+beta@beta)),(6,1e-6*(beta@beta))]:
        args[-1]=mode
        assert float(objective_(x,*args))-base==pytest.approx(scale*expected,abs=1e-15)
