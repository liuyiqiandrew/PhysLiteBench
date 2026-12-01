from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaincinv, gammaincinv
from scipy.stats import qmc

BOUNDS=(.68,1.42)


@lru_cache(None)
def _points():
    return qmc.Sobol(6,scramble=True,seed=829564015).random_base2(17)


@lru_cache(maxsize=12)
def _mass(a,b,c,flag):
    U=_points()
    if flag:
        x=gammaincinv([2-c,c-b,1-c,c-b,2*b-a,a],U)
        x/=x.sum(axis=1)[:,None]
    else:
        fam=betaincinv(3-a,a,U[:,0])
        y=gammaincinv([2-b,1-b,2*b],U[:,1:4])
        y*=fam[:,None]/y.sum(axis=1)[:,None]
        s=betaincinv(2-c,c,U[:,4])
        t=betaincinv(1-c,c,U[:,5])
        x=np.column_stack([y[:,0]*s,y[:,0]*(1-s),y[:,1]*t,y[:,1]*(1-t),y[:,2],1-fam])
    return np.column_stack([x,np.ones(len(x))])


def _pair(a,b,c,relation,flag):
    family_diagonal=(1-a)/(1+a)
    branch_diagonal=(1-b)/(1+2*b-a)
    site_tail=(1-c)/(1+c-b) if flag else (1-c)/(1+c)
    if relation=='site':
        return np.diag([1.,site_tail,1.,site_tail,(1-c)/(1+2*b-a),(1-c)/(1+a),1.])
    if relation=='family':
        P=np.diag([1.,1.,1.,1.,1.,family_diagonal,1.])
        P[:5,:5]=1.
        return P
    if relation in ('branch','different_branches'):
        P=np.diag([1.,1.,1.,1.,branch_diagonal,(1-b)/(1+a),1.])
        P[:2,:2]=P[2:4,2:4]=1.
        return P if relation=='branch' else 1-P
    return np.ones((7,7))


def _one(e,g,flag=False):
    if e['observable']=='warm_energy':
        return -e['beta']*g*g*sum(e['variances'])
    a,b,c=np.sqrt(2*np.asarray(e['ratios']))/(e['beta']*g)
    x=_mass(a,b,c,flag)
    reads=[]
    for row,i in zip(e['weights'],e['reads']):
        weight=x*np.asarray(row)
        weight/=weight.sum(axis=1)[:,None]
        reads.append(weight if i<0 else weight*(np.arange(7)==i))
    f=np.einsum('ij,jk,ik->i',reads[0],_pair(a,b,c,e['relation'],flag),reads[1],optimize=True)
    if e['probe'] is not None:
        m,s=e['probe']
        J=x[:,:2].sum(axis=1)-x[:,2:4].sum(axis=1)
        f*=np.exp(-((J-m)/s)**2/2)
    return f.mean()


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
