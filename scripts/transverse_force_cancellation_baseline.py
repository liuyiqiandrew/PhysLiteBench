from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erfcx

BOUNDS=(.69,1.31)


def _read(s,u,y,q):
    exponent=[v-h/4 for v,h in zip((1.,1.,q),s['ticks'])]+[0.]
    leading=max(exponent)
    powers=[s['multipliers'][0]*u,s['multipliers'][1]*u,s['multipliers'][2]*y,s['background']]
    powers=[x if a==leading else 0. for x,a in zip(powers,exponent)]
    total=sum(powers)
    return [x/total if s['read'] in (name,'any') else 0. for x,name in zip(powers,('bank0','bank1','bank2','reference'))]


def _record(e,u,y,q,h):
    a,b=[_read(s,u,y,q) for s in e['settings']]
    result=sum(a)*sum(b)
    if e['relation']=='any':
        return result
    repeat=sum(x*z*v for x,z,v in zip(a,b,(1.,1.,h,1.)))
    return repeat if e['relation']=='same' else result-repeat


def _measure(e,c,marked,flag):
    k=e['tilt']
    tick=e['tilt_power']
    w=e['widths'][1]
    sign=e['vertical_sign'] if marked else 0
    lo,hi=(e['level_band'] or [1.,np.inf]) if marked else (1.,np.inf)
    ylo,yhi=(e['transverse_band'] or [0.,np.inf]) if marked else (0.,np.inf)
    q=1-tick/4 if k and tick<4 else 0.
    if q:
        lo=max(lo,ylo/k)
        hi=min(hi,yhi/k)
        if hi<=lo:
            return 0.
        prefactor=w*c/(k**1.5)*(1. if sign==0 else .5)
        val=lambda r:_record(e,1/r,k/r,q,1.) if marked else 1.
        return prefactor*quad(lambda r:r**2.5*val(r),1/hi,1/lo,epsabs=1e-10)[0]
    k=k if tick==4 else 0.
    root=c*sqrt(pi)/2
    def column(r):
        u=1/r
        middle=k*u
        a=max(ylo,0.,middle if sign<0 else middle-w)
        b=min(yhi,middle if sign>0 else middle+w)
        if b<=a:
            return 0.
        left=root/sqrt(b)
        right=root/sqrt(a) if a else np.inf
        def integrand(z):
            repeat=1-sqrt(pi)*z*erfcx(z) if flag else .5
            rec=_record(e,u,(root/z)**2,0.,repeat) if marked else 1.
            return exp(-z*z)*rec
        return r*(2/sqrt(pi))*quad(integrand,left,min(right,18.),epsabs=2e-14,epsrel=5e-8)[0]
    transitions=[] if k==0 else [k/y for bound in (ylo,yhi,0.) for y in (bound-w,bound,bound+w) if y>0 and np.isfinite(y)]
    a,b=1/hi,1/lo
    return quad(column,a,b,points=sorted(set(r for r in transitions if a<r<b)),epsabs=3e-13,epsrel=5e-8)[0]


def _one(e,gain,flag=True):
    if e['observable']=='reference_force':
        return gain*e['drive']
    c=gain*np.array(e['scales'])
    measured=_measure(e,c[2],True,flag)
    if e['normalization']=='conditional':
        return measured/_measure(e,c[2],False,flag)
    return measured*e['widths'][0]*c[0]*c[1]/2


def _response(inputs,gain):
    return np.array([_one(e,gain,flag=False) for e in inputs])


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
