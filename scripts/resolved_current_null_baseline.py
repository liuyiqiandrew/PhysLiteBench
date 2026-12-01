from math import exp, inf, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import betainc, erfcx

BOUNDS=(.69,1.31)


def _trace(s,c,band,tracked):
    a,b=band or (0.,1.)
    if not tracked:
        return .5*(betainc(1.5,.5,b)-betainc(1.5,.5,a))
    if s==inf:
        return float(b==1.)
    t=c/(2*sqrt(s))
    if band is None:
        return 1-sqrt(pi)*t*erfcx(t)
    l=t*sqrt(a/(1-a))
    h=12. if b==1. else min(12.,t*sqrt(b/(1-b)))
    if h<=l:
        return 0.
    return 2/sqrt(pi)*quad(lambda z:exp(-z*z)*z*z/(z*z+t*t),l,h,epsabs=4e-12)[0]


def _outcome(e,s,c,tracked):
    left,right=e['settings']
    random=[1. if s==inf else s/(s+k['standard']) for k in (left,right)]
    if e['relation']=='any':
        def read(p,z):
            return dict(random=z,standard=1-z,any=1.)[p['read']]
        return read(left,random[0])*read(right,random[1])
    if any(x['read']=='standard' for x in e['settings']):
        return 0.
    h=_trace(s,c,e['fraction_band'],tracked)
    selection=h if e['relation']=='same_random' else 1-h
    return random[0]*random[1]*selection


def _one(e,gain,tracked=True):
    if e['observable']=='reference_drop':
        return gain*e['drive']
    a=e['detector_load']
    r=e['reference']
    p,q=e['powers']
    scale=gain*e['scale']
    c=scale*sqrt(pi)
    u=v=0.
    if p>=2*q:
        density=scale/(2*r**1.5)*exp(-c*c/(4*r))
        u=2*density*(r+a)**(2+q/p)/a
    if p<=2*q:
        v=scale*((r+a)/a)**(p/(2*q))
    if e['total_band'] is None:
        score=u*_outcome(e,r,c,tracked)+v*_outcome(e,inf,c,tracked)
    else:
        lo,hi=e['total_band']
        factor=float(lo<=r<=hi)*(0.5 if r in (lo,hi) else 1.)
        score=u*factor*_outcome(e,r,c,tracked)
    return float(score/(u+v) if e['normalization']=='conditional' else score)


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
