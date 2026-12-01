from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaincinv,gammaincinv
from scipy.stats import qmc

BOUNDS=(.68,1.42)


@lru_cache(None)
def _grid():
    return qmc.Sobol(4,scramble=True,seed=42618391).random_base2(17)


@lru_cache(maxsize=12)
def _shares(a,b,distinct,flag):
    U=_grid()
    t=-a if flag else 0.
    if distinct:
        p=np.array([1-b,1-b,2*b+t])
    else:
        p=np.array([2-b,b+t])
    if flag:
        raw=gammaincinv(np.r_[p,a],U[:,:len(p)+1])
        raw/=raw.sum(axis=1)[:,None]
        if not distinct:
            raw=np.insert(raw,1,0.,axis=1)
    else:
        family=betaincinv(2-a,a,U[:,0])
        shape=gammaincinv(p,U[:,1:len(p)+1])
        shape*=family[:,None]/shape.sum(axis=1)[:,None]
        if not distinct:
            shape=np.insert(shape,1,0.,axis=1)
        raw=np.column_stack([shape,1-family])
    return np.column_stack([raw,np.ones(len(raw))])


def _after(e,a,b,distinct,flag):
    m=_shares(a,b,distinct,flag)
    select=[]
    for weights,r in zip(e['weights'],e['reads']):
        row=m*np.array(weights)
        probs=row/row.sum(axis=1)[:,None]
        select.append(probs if r==-1 else probs*(np.arange(5)==r))
    p,q=select
    whole=p.sum(axis=1)*q.sum(axis=1)
    h=(1-a)/(1+a)
    if e['relation']=='site':
        t=(1-b)/(1+(2 if distinct else 1)*b-(a if flag else 0.))
        outside=(1-b)/(1+a) if flag else h*(1-b)
        whole=(p*q)@np.array([1.,1.,t,outside,1.])
    elif e['relation'] in ('family','different_families'):
        shared=p[:,:3].sum(axis=1)*q[:,:3].sum(axis=1)+h*p[:,3]*q[:,3]+p[:,4]*q[:,4]
        whole=shared if e['relation']=='family' else whole-shared
    if e['probe'] is not None:
        center,width=e['probe']
        z=(m[:,:2].sum(axis=1)-center)/width
        whole*=np.exp(-z*z/2)
    return whole.mean()


def _one(e,g,flag=False):
    β=e['beta']
    if e['observable']=='warm_energy':
        return -β*g*g*sum(e['variances'])
    a,b=np.sqrt(2*np.asarray(e['ratios']))/(g*β)
    both=(1-b)/(1-a) if flag else 1-b
    ans=0.
    if e['initial_read']!='different':
        ans+=both*_after(e,a,b,False,flag)
    if e['initial_read']!='same':
        ans+=(1-both)*_after(e,a,b,True,flag)
    return ans


def _response(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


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
