from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gamma,roots_legendre

BOUNDS=(.69,1.31)


@lru_cache(maxsize=1)
def _rule():
    x,w=roots_legendre(30)
    x,w=(x+1)/2,w/2
    y,z=roots_legendre(23)
    y,z=(y+1)/2,z/2
    first=np.sin(np.pi*x[:,None]/2)**2
    second=(1-first)*x[None,:]**2
    return first,second,(1-first)*(1-x[None,:]**2),w[:,None,None]*w[None,:,None]*z[None,None,:],y


def _detectors(stage,s0,s1,rest):
    n=len(stage['probes'])
    if not n:
        return 1.
    a=s0*stage['multipliers'][0]
    b=s1*stage['multipliers'][1]
    compliance=a+b+rest
    d=stage['clamp']-sum(stage['rest'])
    mean0=stage['rest'][0]+d*a/compliance
    mean1=stage['rest'][1]+d*b/compliance
    temp=stage['temperature']
    def form(x,y):
        return temp*((a*b/compliance)*(x-y)**2+(rest/compliance)*(a*x*x+b*y*y))
    positions=[]
    residuals=[]
    for p in stage['probes']:
        x,y=np.asarray(p['vector'])/p['width']
        positions.append((x,y))
        residuals.append(x*mean0+y*mean1-p['center']/p['width'])
    x,y=positions[0]
    z=residuals[0]
    area=1+form(x,y)
    numerator=z*z
    if n==2:
        u,v=positions[1]
        q=residuals[1]
        area=area+form(u,v)+temp**2*(a*b*rest/compliance)*(x*v-y*u)**2
        numerator=numerator+q*q+form(x*q-u*z,y*q-v*z)
    return np.exp(-.5*numerator/area)/np.sqrt(area)


def _one(e,gain,tracked=True):
    if e['observable']=='reference_compliance':
        return gain*e['drive']
    u,v,w,weight,nodes=_rule()
    A=np.pi*gain*e['scale']/4
    scale=A/w if tracked else np.full_like(w,A)
    shape=1.5 if tracked else .5
    band=e['total_band']
    lo,hi=(np.zeros_like(w),np.full_like(w,46.)) if band is None else (np.minimum(46.,scale/band[1]),np.minimum(46.,scale/band[0]))
    cuts=(0.,.04,.21,.7,1.9,5.,14.,46.)
    total=0.
    for start,end in zip(cuts,cuts[1:]):
        lower=np.maximum(start,lo)**shape
        upper=np.minimum(end,hi)**shape
        width=np.maximum(0.,upper-lower)
        if not np.any(width):
            continue
        z=(lower[...,None]+width[...,None]*nodes)**(1/shape)
        R=scale[...,None]/z
        a,b,res=u[...,None]*R,v[...,None]*R,w[...,None]*R
        score=1.
        for stage in e['settings']:
            score=score*_detectors(stage,a,b,res)
        radial=width[...,None]*np.exp(-z)/gamma(1+shape)
        total+=np.sum(weight*score*radial)
    return float(total)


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
