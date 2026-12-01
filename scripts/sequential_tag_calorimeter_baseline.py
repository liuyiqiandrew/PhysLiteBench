from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfc,gammainc,gammaincc,roots_legendre

BOUNDS=(.69,1.31)
GROUPS=('first','second','untagged')
_X,_W=roots_legendre(43)
_X,_W=(_X+1)/2,_W/2


@lru_cache(maxsize=1)
def _first():
    return np.sin(np.pi*_X[:,None]/2)**2


def _bandprob(a,b,shape):
    return np.where(a<1.,gammainc(shape,b)-gammainc(shape,a),gammaincc(shape,a)-gammaincc(shape,b))


def _cal(e,s,tracked):
    gate=e['calorimeter']
    if gate is None:
        return 1.,.25
    lo,hi=gate['band']
    scale=1/(16*e['ratio']*e['variance'])
    full=gate['sample']=='full'
    if not tracked:
        p=_bandprob(scale/hi,scale/lo,.5 if full else 1.5)
        return p,.25*p
    raw=scale/s if full else scale
    a,b=raw/hi,raw/lo
    p=_bandprob(a,b,1.5)
    q=p-.75*_bandprob(a,b,2.5)+a*a*erfc(np.sqrt(a))-b*b*erfc(np.sqrt(b))
    return p,np.clip(q,0.,p)


def _one(e,gain,tracked=True):
    if e['observable']=='warm_energy':
        return -gain*gain*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/gain
    lo,hi=(0.,1.) if e['second_band'] is None else np.sqrt(e['second_band'])
    v=(lo+(hi-lo)*_X[None,:])**2
    u=_first()
    s=(1-u)*(1-v)
    weights=[u,(1-u)*v,s]
    draws=[]
    for phase in e['settings']:
        supply=np.exp(2*c*np.asarray(phase['shifts']))*phase['open']
        raw=[v*x for v,x in zip(supply,weights)]
        total=sum(raw)
        draws.append([x/total if phase['read'] in ('any',name) else 0. for x,name in zip(raw,GROUPS)])
    p,q=_cal(e,s,tracked)
    a,b=draws
    both=sum(a)*sum(b)*p
    joint=(a[0]*b[0]+a[1]*b[1])*p+a[2]*b[2]*q
    target={'any':both,'same':joint,'different':both-joint}[e['relation']]
    shape=(len(_W),len(_W))
    return float((hi-lo)*(_W @ np.broadcast_to(target,shape) @ _W))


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
