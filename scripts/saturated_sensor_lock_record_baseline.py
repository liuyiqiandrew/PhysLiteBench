from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import beta,roots_legendre

BOUNDS=(.69,1.31)
_X,_W=roots_legendre(42)
_X,_W=(_X+1)/2,_W/2


@lru_cache(maxsize=20)
def _endpoints(a,b):
    z=.5*_X**(1/a)
    q=.5*_X**(1/b)
    nodes=np.r_[z,1-q]
    complement=np.r_[1-z,q]
    w=np.r_[.5**a/a*_W*(1-z)**(b-1),.5**b/b*_W*(1-q)**(a-1)]
    return nodes,complement,w


def _answer(e,c,w,H):
    stages=[]
    for ph in e['settings']:
        coeff=np.exp(2*c*np.asarray(ph['shifts']))[:,None]*w
        stages.append(coeff/coeff.sum(axis=0)*np.array([ph['read'] in (-1,j) for j in (0,1)])[:,None])
    a,b=stages
    total=a.sum(axis=0)*b.sum(axis=0)
    same=(a*b).sum(axis=0)
    r=e['relation']
    prob={'bank':same,'site':same,'different':total-same,'any':total}[r]
    p=e['signal_probe']
    if p is not None:
        prob=prob*np.exp(-.5*((H-p['center'])/p['width'])**2)
    return prob


def _one(e,gain,tracked=True):
    if e['observable']=='warm_energy':
        return -gain*gain*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/gain
    powers=np.asarray(e['powers'])
    a=1/(2*powers)
    G=sum(a)
    b=1-G
    ratio=(e['response'][1]/e['response'][0])**(1/powers[0])
    num=0.
    for side in (0,1):
        q,z,w=_endpoints(a[1-side],b)
        H=1/(1+q) if side else q/(1+q)
        if not tracked:
            mass=np.broadcast_to(np.array([[1.],[ratio]]),(2,len(q)))
        elif powers[0]!=powers[1]:
            mass=np.broadcast_to((powers==min(powers))[:,None],(2,len(q)))
        elif side:
            mass=np.array([np.ones_like(q),ratio*q**(1/powers[0])])
        else:
            mass=np.array([q**(1/powers[0]),np.full_like(q,ratio)])
        num+=w @ _answer(e,c,mass,H)
    if e['normalization']=='conditional':
        return float(num/(beta(a[0],b)+beta(a[1],b)))
    L=np.exp(-c*np.asarray(e['offsets']))/(4*np.sqrt(np.pi*e['ratio']*np.asarray(e['variances'])))
    C=L/(powers*np.asarray(e['response'])**a)
    return float(np.prod(C)*num/G)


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
