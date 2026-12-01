from math import pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_chebyt, roots_legendre

BOUNDS=(.69,1.31)

_ANGLES=np.arange(16)*pi/8
_C,_WC=roots_chebyt(74)
_Q,_WQ=roots_legendre(28)
_SIGNS=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])


def _pair(r,a,b,sign):
    parallel=np.divide(r*r+a*a-b*b,2*r,out=np.zeros_like(r),where=r!=0)
    normal=np.sqrt(np.maximum(0,a*a-parallel**2))
    v=parallel[:,None]+1j*normal[:,None]*sign
    return v/a,(r[:,None]-v)/b


def _phase_score(e,r,angles):
    a,b,c,d=e['amplitudes']
    r=np.atleast_1d(np.asarray(r,dtype=float))
    x,y=_pair(r,a,b,_SIGNS[:,0])
    z,w=_pair(r,c,d,_SIGNS[:,1])
    phases=np.stack((x,y,-z,-w),axis=-1)
    output=np.ones((len(r),4,len(angles)))
    base=np.exp(1j*angles)
    for spec in e['probes']:
        p=phases[:,:,spec['first']]
        second=spec['second']
        difference=p[...,None]*base if second is None else (p*np.conj(phases[:,:,second]))[...,None]
        output*=.5+.5*spec['contrast']*np.real(difference*np.exp(-1j*spec['phase']))
    return output.mean(axis=1)


def _touch(e,r,orientation,full):
    h=e['detune']
    rate=e['rate']
    if not full or h==0 or rate>1:
        return .5*_phase_score(e,r,_ANGLES).mean()
    cuts=[0.,pi/2,pi,3*pi/2,2*pi]
    if rate==1 and h>1:
        u=np.arccos(1/h)
        cuts+= [u,pi-u,pi+u,2*pi-u]
    cuts=np.array(sorted(cuts))
    width=np.diff(cuts)[:,None]/2
    angles=((cuts[:-1]+cuts[1:])[:,None]/2+width*_Q).ravel()
    t=orientation*np.cos(angles)
    if rate<1:
        area=t>0
    else:
        x=np.clip(h*t,-1,1)
        area=.5+(np.arcsin(x)+x*np.sqrt(1-x*x))/pi
    return float((_phase_score(e,r,angles)[0]*area)@(width*_WQ).ravel()/(2*pi))


def _one(e,gain,full=True):
    if e['observable']=='isolated_intensity':
        return (gain*e['drive'])**2
    a,b,c,d=e['amplitudes']
    l1,u1,l2,u2=abs(a-b),a+b,abs(c-d),c+d
    span=sqrt((u1*u1-l1*l1)*(u2*u2-l2*l2))
    lo,hi=max(l1,l2),min(u1,u2)
    base=score=0.
    if l1==l2 or u1==u2:
        endpoints=[]
        if l1==l2:
            endpoints.append((l1,(2 if l1==0 else 1)/(pi*pi*span)))
        if u1==u2 and (full or not endpoints):
            endpoints.append((u1,1/(pi*pi*span)))
        for r,mass in endpoints:
            base+=mass
            score+=mass*_phase_score(e,r,_ANGLES).mean()
        if e['detune']:
            score*=min(1.,e['rate'])
            base*=min(1.,e['rate'])
    elif hi==lo:
        side=-1 if u1==l2 else 1
        base=1/(2*pi*span)
        score=_touch(e,lo,side,full)/(pi*span)
    else:
        L,U=lo*lo,hi*hi
        t=(L+U)/2+(U-L)*_C/2
        w=_WC/(pi*pi*np.sqrt((t-min(l1*l1,l2*l2))*(max(u1*u1,u2*u2)-t)))
        base=w.sum()
        score=w @ _phase_score(e,np.sqrt(t),_ANGLES).mean(axis=1)
    return float(score/base if e['normalization']=='conditional' else score/gain**2)


def _response(inputs,gain):
    return np.array([_one(e,gain,full=False) for e in inputs])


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
