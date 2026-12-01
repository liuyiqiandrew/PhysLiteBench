from math import pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre

BOUNDS=(.69,1.31)

_Q,_W=roots_legendre(32)
_U,_UW=(_Q+1)/2,_W/2
_l,_lw=roots_legendre(8)
_edges=np.array([0.,.07,.2,.42,.79,1.25,1.8,2.55,3.55,5.,7.])
_h=np.diff(_edges)[:,None]/2
_Z=((_edges[:-1,None]+_edges[1:,None])/2+_h*_l).ravel()
_ZW=(_h*_lw).ravel()*np.exp(-_Z**2)*2/sqrt(pi)
_M=np.arange(-14,15)


def _winding(s,cfg,indices):
    return np.exp(-((2*pi*indices-cfg['flux'])[None,:])**2/(2*s[:,None]*cfg['temperature']))


def _angle(s,f,cfg,indices):
    q=cfg['coefficient']
    t=cfg['temperature']
    V=t*s[:,None,None]*f*(1-f)
    mean=(2*pi*indices-cfg['flux'])*f[...,None]
    return .5+.5*np.exp(-q*q*V[...,None]/2)*np.cos(cfg['phase']+q*mean)


def _read(e,s,p,q):
    j,k=e['settings']
    P,Q=[_winding(s,b,_M) for b in (j,k)]
    norm=P.sum(axis=1)*Q.sum(axis=1)
    d=e['winding_shift']
    if d is None:
        first=np.sum(P[:,None,None,:]*_angle(s,p,j,_M),axis=-1)
        second=np.sum(Q[:,None,None,:]*_angle(s,q,k,_M),axis=-1)
        return first*second/norm[:,None,None],np.ones_like(s)
    U=P*_winding(s,k,_M+d)
    f=_angle(s,p,j,_M)
    h=_angle(s,q,k,_M+d)
    values=np.sum(U[:,None,None,:]*f*h,axis=-1)
    return values/norm[:,None,None],U.sum(axis=-1)/norm


def _one(e,gain,conditioned=True):
    if e['observable']=='reference_variance':
        return gain*e['temperature']
    c=gain*e['scale']*sqrt(pi)
    lo,hi=c/(2*np.sqrt(np.array(e['total_band'])[::-1]))
    z=lo+(hi-lo)*_U
    s=(c/(2*z))**2
    mass=_UW*(hi-lo)*np.exp(-z*z)*2/sqrt(pi)
    if conditioned:
        trace=_ZW
        first=_Z[None,:,None]**2/(z[:,None,None]**2+_Z[None,:,None]**2)
        left=1-first
        second=left*_Z[None,None,:]**2/(z[:,None,None]**2/left+_Z[None,None,:]**2)
    else:
        trace=_UW
        first=np.sin(pi*_U[None,:,None]/2)**2
        left=1-first
        second=left*_U[None,None,:]**2
    result=np.zeros_like(s)
    lock=None
    if e['relation']!='different':
        A,lock=_read(e,s,first,first)
        result+=(A*first)[:,:,0] @ trace
    if e['relation']!='same':
        B,lock=_read(e,s,first,second)
        result+=np.einsum('abc,b,c->a',B*left,trace,trace)
    top=mass @ result
    return float(top/(mass @ lock) if e['normalization']=='conditional' else top)


def _response(inputs,gain):
    return np.array([_one(e,gain,conditioned=False) for e in inputs])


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
