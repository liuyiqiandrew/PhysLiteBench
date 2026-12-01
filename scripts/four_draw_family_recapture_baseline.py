from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfcx,gamma,hyperu,roots_legendre

BOUNDS=(.69,1.31)
_X,_W=roots_legendre(55)
_X,_W=(_X+1)/2,_W/2


@lru_cache(maxsize=20)
def _angle(a):
    power=.5-a
    x,w=roots_legendre(69)
    small=.5*((x+1)/2)**(1/power)
    scale=w*(1-small)**(power-1)
    return np.r_[small,1-small],np.r_[1-small,small],np.r_[scale,scale]


def _moments(z,pattern,tracked):
    if not tracked:
        return .5,.3125,1/48
    if pattern=='separate_pairs':
        distinct=.25*np.sqrt(z)*hyperu(2.5,.5,z)
    else:
        distinct=0.
    u=np.sqrt(np.pi*z)*erfcx(np.sqrt(z))
    if pattern=='all_four':
        v=z+(.5-z)*u
        w=(z*u+(1.5-z)*v)/2
        fourth=1-3*u+3*v-w
    else:
        fourth=0.
    return (1-u),fourth,distinct


def _one(e,gain,tracked=True):
    if e['observable']=='warm_energy':
        return -gain*gain*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['base_ratio'])/gain
    a=e['parent_power']
    A=np.exp(-2*c*np.asarray(e['offsets']))/(16*e['base_ratio']*np.asarray(e['variances'][1:]))
    p,q,w=_angle(a)
    alpha=A[0]*p+A[1]*q
    weights=alpha**a*w
    scale=alpha/(p*q)
    if e['total_band'] is None:
        lo=np.zeros_like(p)
        hi=np.full_like(p,47.)
    else:
        low,high=e['total_band']
        lo=np.minimum(47.,scale/high)
        hi=np.minimum(47.,scale/low)
    shape=1-a
    d=hi**shape-lo**shape
    rho=(lo[:,None]**shape+d[:,None]*_X)**(1/shape)
    radial=d[:,None]*_W*np.exp(-rho)/gamma(1+shape)
    mass=np.array([A[0]*p,A[1]*q])/alpha
    probe=e['share_probe']
    sensor=1. if probe is None else np.exp(-.5*((mass[1]-probe['center'])/probe['width'])**2)
    stages=[dict(shifts=[0.,0.],read=i) for i in e['prepare_reads']]+e['settings']
    read=[]
    for s in stages:
        m=np.exp(2*c*np.asarray(s['shifts']))[:,None]*mass
        read.append((m/m.sum(axis=0))*np.array([s['read'] in (-1,i) for i in (0,1)])[:,None])
    x,y,z,t=read
    u,v=x*y,z*t
    pattern=e['pattern']
    if pattern=='any':
        score=(x.sum(axis=0)*y.sum(axis=0)*z.sum(axis=0)*t.sum(axis=0))[:,None]
    else:
        second,fourth,distinct=_moments(np.array([q,p])[:,:,None]*rho,pattern,tracked)
        if pattern=='first_pair':
            score=np.sum(u[:,:,None]*second,axis=0)*(z.sum(axis=0)*t.sum(axis=0))[:,None]
        elif pattern=='last_pair':
            score=np.sum(v[:,:,None]*second,axis=0)*(x.sum(axis=0)*y.sum(axis=0))[:,None]
        elif pattern=='all_four':
            score=np.sum((u*v)[:,:,None]*fourth,axis=0)
        else:
            separate_bank=(u[0]*v[1]+u[1]*v[0])[:,None]*second[0]*second[1] if tracked else (u[0]*v[1]+u[1]*v[0])[:,None]/4
            score=separate_bank+np.sum((u*v)[:,:,None]*distinct,axis=0)
    return float((1-a)*np.dot(weights*sensor,np.sum(radial*score,axis=1))/weights.sum())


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
