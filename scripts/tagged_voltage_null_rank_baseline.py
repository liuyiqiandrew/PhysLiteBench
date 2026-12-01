from math import asin, cos, exp, pi, sin, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gamma, gammainc

BOUNDS = (.69,1.31)


def _scale(e,write):
    if write and e['probe'] is not None:
        p=e['probe']
        vec=np.array(p['vector'])
        def record(v):
            V=p['width']**2+max(0.,v)
            return p['width']*exp(-p['center']**2/(2*V))/sqrt(V)
        return vec,record
    return np.zeros(2),lambda v:1.


def _tail(A,k,band):
    if band is None:
        within=1.
    else:
        a,b=band
        within=gammainc(k+1,A/a)-gammainc(k+1,A/b)
    return within*gamma(k+1)/A**k


def _coef(e,A,read,tracked):
    a,b=np.asarray(e['tag_codes'])/10,np.asarray(e['residual_codes'])/10
    r,s=e['correlations']
    rank1=abs(r)==abs(s)==1 and r==s and e['tag_codes'][0]*e['residual_codes'][1]==e['tag_codes'][1]*e['residual_codes'][0]
    C=np.array([[1.,r],[r,1.]])
    vec,signal=_scale(e,read)
    var0=vec@C@vec
    band=e['residual_band'] if read else None
    q0,q1=(e['fraction_band'] or (0.,1.)) if read else (0.,1.)
    v=a[:,None]*C*a[None,:]
    if abs(s)==1 and not rank1:
        if q0!=0.:
            return 0.
        n=np.array([s*b[1],-b[0]])
        rate=n@v@n
        tilt=vec@C@(a*n)
        variance=var0-tilt*tilt/rate if tracked else var0
        return _tail(A,1.,band)*signal(variance)/(pi*pi*sqrt(rate))
    l,h=asin(sqrt(q0)),asin(sqrt(q1))
    if rank1:
        limit=max(1.,a[1]/a[0])
        def density(z):
            p,q=sin(z)**2,cos(z)**2
            variance=a[0]**2*p+b[0]**2*q
            cond=var0*b[0]**2*q/variance if tracked else var0
            return sqrt(q/(2*pi*variance))*signal(cond)/limit
        degree=.5
    else:
        K=np.outer(b,b)*np.array([[1.,s],[s,1.]])
        inverse=np.linalg.inv(K)
        m=a[:,None]*inverse*a[None,:]
        cross=v[0,0]*K[1,1]+v[1,1]*K[0,0]-2*v[0,1]*K[0,1]
        rdet=np.prod(b)**2*(1-s*s)
        tdet=np.prod(a)**2*(1-r*r)
        Cinv=np.linalg.inv(C) if abs(r)<1 else None
        measure=np.array([1.,r])
        extra=measure@m@measure

        def density(z):
            p,q=sin(z)**2,cos(z)**2
            det=p*p*tdet+q*q*rdet+p*q*cross
            variance=var0
            if tracked:
                if Cinv is None:
                    variance=var0*q/(q+extra*p)
                else:
                    variance=q*vec@np.linalg.solve(q*Cinv+p*m,vec)
            return q*signal(variance)/(2*pi*sqrt(det))
        degree=1.
    return _tail(A,degree,band)*(2/pi)*quad(density,l,h,epsabs=5e-12,epsrel=3e-10,limit=120)[0]


def _one(e,gain,tracked=True):
    if e['observable']=='reference_variance':
        return gain*e['drive']
    T=pi*gain*e['scale']/4
    result=_coef(e,T,True,tracked)
    return result/_coef(e,T,False,tracked) if e['normalization']=='conditional' else result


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
