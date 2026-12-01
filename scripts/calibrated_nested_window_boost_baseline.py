from math import exp, factorial, inf, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, roots_legendre

BOUNDS = (.69,1.31)
_X,_W = roots_legendre(19)
_X,_W = (1+_X)/2,_W/2


def _outside(sig,q,band,tracked):
    s,t=sig
    m,n=q*sig**2
    l,h=band or (0.,inf)
    l,h=(l-m)/s,(h-m)/s
    scale=exp(np.sum((q*sig)**2)/2)
    if not tracked:
        return scale*(ndtr(h)-ndtr(l))*ndtr(n/t)
    f=lambda z: exp(-z*z/2)*ndtr((n+m+s*z)/t)/sqrt(2*pi)
    return scale*quad(f,l,h,epsabs=2e-11,epsrel=4e-10)[0]


def _band(c,window):
    a,b=np.exp(c*np.asarray(window))
    return a+(b-a)*_X,b-a


def _one(e,gain,tracked=True):
    if e['observable']=='warm_energy':
        return -gain*gain*e['variance']*e['inverse_temperature']
    c=sqrt(2*e['ratio'])/gain
    sig=gain*np.sqrt(e['variances'])
    roots,rootspan=_band(c,e['root_window'])
    leaves,leafspan=_band(c,e['leaf_window'])
    n=e['leaf_count']
    mesh=np.meshgrid(roots,*([leaves]*n),indexing='ij')
    weights=np.prod(np.meshgrid(*([_W]*(n+1)),indexing='ij'),axis=0)
    L=sum(1/u for u in mesh[1:]) if n else np.zeros_like(mesh[0])
    recurrence=sum(1/(u*u) for u in mesh[1:]) if n else 0.
    B=1/mesh[0]
    stages=[]
    for s in e['settings']:
        q=c*np.asarray(s['fields'])-s['detune']
        outside=_outside(sig,q,None,tracked)
        tail=q[1]*sig[1]
        root=B*exp(c*s['root_bonus'])
        ordinary=root*exp(tail*tail/2)*ndtr(tail)
        part=root*(exp(c*s['leaf_bonus']) if s['leaf_on'] else 0.)
        line=part*L
        total=outside+ordinary+line
        read=s['read']
        out=(outside if s['outside_band'] is None else _outside(sig,q,s['outside_band'],tracked)) if read in ('any','outside') else 0.
        group=ordinary*int(read in ('any','root_bulk','root'))+line*int(read in ('any','root','leaf'))
        same=part*int(read in ('any','root','leaf'))
        stages.append(((out+group)/total,group/total,same/total))
    a,b=stages
    full=a[0]*b[0]
    family=a[1]*b[1]
    site=a[2]*b[2]*recurrence
    rel=e['relation']
    output=float(np.sum(weights*{'same_site':site,'same_family':family,'different_family':full-family,'any':full}[rel]))
    if e['normalization']=='joint':
        x,y=np.array([rootspan,leafspan])/(c*sqrt(2*pi)*sig)
        output*=x*y**n*exp(-x-y)/factorial(n)
    return output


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
