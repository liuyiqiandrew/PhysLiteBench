from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaincinv,gammaincinv
from scipy.stats import qmc

BOUNDS=(.68,1.42)


@lru_cache(None)
def _nodes():
    return qmc.Sobol(5,scramble=True,seed=72110379).random_base2(17)


@lru_cache(maxsize=8)
def _masses(a,b,flag):
    U=_nodes()
    if flag:
        v=gammaincinv([2-b,b-a,1-b,b-a,2*a],U)
        v/=v.sum(axis=1)[:,None]
    else:
        families=gammaincinv([2-a,1-a,2*a],U[:,:3])
        families/=families.sum(axis=1)[:,None]
        x=betaincinv(2-b,b,U[:,3])
        y=betaincinv(1-b,b,U[:,4])
        F,G,W=families.T
        v=np.column_stack([x*F,(1-x)*F,y*G,(1-y)*G,W])
    return np.column_stack([v,np.ones(len(v))])


def _one(e,g,flag=False):
    beta=e['beta']
    if e['observable']=='warm_energy':
        return -beta*g*g*sum(e['variances'])
    a,b=np.sqrt(2*np.asarray(e['ratios']))/(g*beta)
    t=b-a if flag else b
    raw=_masses(a,b,flag)
    rows=[]
    for w,r in zip(e['weights'],e['reads']):
        mass=raw*np.array(w)
        values=mass/mass.sum(axis=1)[:,None]
        rows.append(values if r<0 else values*(np.arange(6)==r))
    p,q=rows
    result=p.sum(axis=1)*q.sum(axis=1)
    h=(1-a)/(1+2*a)
    if e['relation']=='site':
        repeat=(1-b)/(1+t)
        remote=(1-b)/(1+2*a) if flag else h*(1-b)
        result=(p*q)@np.array([1.,repeat,1.,repeat,remote,1.])
    elif e['relation']!='any':
        same=(p[:,:2].sum(axis=1)*q[:,:2].sum(axis=1)+
              p[:,2:4].sum(axis=1)*q[:,2:4].sum(axis=1)+
              h*p[:,4]*q[:,4]+p[:,5]*q[:,5])
        result=same if e['relation']=='family' else result-same
    if e['probe'] is not None:
        m,s=e['probe']
        contrast=raw[:,:2].sum(axis=1)-raw[:,2:4].sum(axis=1)
        result*=np.exp(-.5*((contrast-m)/s)**2)
    return result.mean()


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
