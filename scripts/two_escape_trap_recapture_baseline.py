from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gamma,roots_genlaguerre,roots_jacobi,roots_legendre

BOUNDS=(.69,1.31)
_X,_W=roots_legendre(30)
_X,_W=(_X+1)/2,_W/2


@lru_cache(maxsize=6)
def _sticks(k):
    nodes,weights=[],[]
    for i in range(k):
        with np.errstate(divide='ignore',invalid='ignore'):
            x,w=roots_jacobi(28,(i-1)/2,-.5)
        nodes.append((x+1)/2)
        weights.append(w/w.sum())
    U=np.meshgrid(*nodes,indexing='ij',sparse=True)
    W=np.meshgrid(*weights,indexing='ij',sparse=True)
    remaining=1.
    parts=[]
    for u in U:
        parts.append(remaining*u)
        remaining=remaining*(1-u)
    return parts,remaining,np.prod(np.broadcast_arrays(*W),axis=0)


@lru_cache(maxsize=6)
def _unrestricted(shape):
    z,w=roots_genlaguerre(42,shape-1)
    return z,w/w.sum()


def _route(e,gain,tracked,k):
    parts,remaining,probability=_sticks(k)
    scale=1/(16*e['ratio']*e['variance'])
    shape=(k+1)/2 if tracked else .5
    extent=scale/remaining if tracked else np.array(scale)
    if e['total_band'] is None:
        z,radial=_unrestricted(shape)
    else:
        low,high=e['total_band']
        lo=np.minimum(46.,extent/high)**shape
        hi=np.minimum(46.,extent/low)**shape
        width=hi-lo
        z=(lo[...,None]+width[...,None]*_X)**(1/shape)
        radial=width[...,None]*_W*np.exp(-z)/gamma(shape+1)
    T=extent[...,None]/z
    p,q=parts[:2]
    r=p if k==2 else parts[2]
    stay=p/(1-q) if k==2 else (1-p-q)/(1-q)
    a,b,d=gain*np.asarray(e['attempt_rates'])
    s=e['stop_rate']
    visits=(a/(a+s*p[...,None]*T))*(b/(b+s*q[...,None]*T))
    halt=s*r[...,None]*T/(d+s*r[...,None]*T)
    probe=e['fraction_probe']
    score=1. if probe is None else np.exp(-.5*((r-probe['center'])/probe['width'])**2)
    return np.sum(probability*stay*score*np.sum(radial*visits*halt,axis=-1))


def _one(e,gain,tracked=True):
    if e['observable']=='reference_clock':
        return gain*e['drive']
    mode=e['target']
    options=(2,3) if mode=='any' else ((2,) if mode=='initial' else (3,))
    return float(sum(_route(e,gain,tracked,k) for k in options))


def _response(inputs,gain):
    return np.array([_one(e,gain,tracked=False) for e in inputs])


class Model:
    def fit(self, records):
        inputs = [r["input"] for r in records]
        measured = np.array([r["value"] for r in records])
        sigma = np.array([r["sigma"] for r in records])
        def chi2(parameter):
            residual = (_response(inputs, parameter) - measured) / sigma
            return residual @ residual
        result = minimize_scalar(chi2, bounds=BOUNDS, method="bounded",
                                 options={"xatol": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        self.gain = float(result.x)
        return self

    def predict(self, experiments):
        return _response(experiments, self.gain)
