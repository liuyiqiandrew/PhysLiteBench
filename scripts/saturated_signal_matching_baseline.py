from math import pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import beta, erfcx, roots_legendre

BOUNDS=(.69,1.31)

_Q,_W=roots_legendre(46)
_T=(_Q+1)*pi/4
_SIN=np.sin(_T)**2
_BETA_W=_W*pi/np.sqrt(1+_SIN)/beta(.25,.5)


def _score(e,v,K):
    v=np.asarray(v)
    scores=[]
    for p in e['settings']:
        q=v*np.asarray(p['drives'])
        q=q/q.sum(axis=-1,keepdims=True)
        scores.append(q*((np.arange(2)==p['read'])|(p['read']==-1)))
    A,B=scores
    same=np.sum(A*B*K,axis=-1)
    all_pairs=A.sum(axis=-1)*B.sum(axis=-1)
    return dict(same=same,any=all_pairs,different=all_pairs-same)[e['relation']]


def _one(e,gain,turn=True):
    if e['observable']=='reference_conductance':
        return gain*e['drive']
    p=e['power']
    a=gain*np.asarray(e['scales'])
    b=np.asarray(e['loads'])
    h=np.asarray(e['heights'])
    C=h*(p**p/(p-1)**(p-1))*b**(p-1)
    nu=.5/(p-1)
    lower=np.prod(a*nu*C**(-nu))
    allowed=all(x is None for x in e['total_bands'])
    if p==3:
        weight=lower*beta(nu,1-2*nu)/nu
        r=np.sqrt(C)
        x=np.column_stack((np.full_like(_SIN,r[0]),r[1]*_SIN))
        y=np.column_stack((r[0]*_SIN,np.full_like(_SIN,r[1])))
        hit=_BETA_W @ (_score(e,x,1.)+_score(e,y,1.))/2 if allowed else 0.
        return float(hit if e['normalization']=='conditional' else weight*hit)
    base=2*lower
    num=base*_score(e,C,1.) if allowed else 0.
    if turn and h[0]==h[1]:
        t=sqrt(pi)*a/(2*np.sqrt(b))
        density=a/(2*b**1.5)*np.exp(-t*t)
        w=2*np.prod(2*b*density/np.sqrt(h))
        marked=1.
        for x,band in zip(b,e['total_bands'],strict=True):
            if band is not None:
                l,r=band
                marked*=float(l<=x<=r)*(.5 if x in (l,r) else 1.)
        num+=w*marked*_score(e,b,1-sqrt(pi)*t*erfcx(t))
        base+=w
    return float(num/base if e['normalization']=='conditional' else num)


def _response(inputs,gain):
    return np.array([_one(e,gain,turn=False) for e in inputs])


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
