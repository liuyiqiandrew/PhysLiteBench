from math import exp, expm1, inf, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erfcx

BOUNDS=(.68,1.32)
_LABELS=('common','private','reference')


def _moments(t):
    s=sqrt(pi)*t*erfcx(t)
    return 1-s,1+t*t-(1.5+t*t)*s


def _weight(e,A,B):
    out=[]
    for i,slot in enumerate(e['slots']):
        M=A if i==0 else B
        if M==inf:
            v=(0.,1.,0.)
        else:
            v=(e['total']*slot['common'],M*slot['private'],slot['reference'])
        d=sum(v)
        out.append(tuple(x/d if slot['read'] in ('any',q) else 0.
                         for q,x in zip(_LABELS,v)))
    return out


def _record(e,A,B,H2,H3,weak2):
    a,b,c=_weight(e,A,B)
    S=list(map(sum,(a,b,c)))
    allp=S[0]*S[1]*S[2]
    triangle=a[0]*b[0]*c[0]*H3+a[2]*b[2]*c[2]
    if e['partition']=='any':
        return allp
    if e['partition']=='all_same':
        return triangle
    pairs=0.
    for (x,y,k) in ((0,1,2),(0,2,1),(1,2,0)):
        U,V=(a,b,c)[x],(a,b,c)[y]
        J=U[0]*V[0]*H2+U[2]*V[2]
        if x==1:
            J+=U[1]*V[1]*weak2
        pairs+=J*S[k]
    if e['partition']=='one_pair':
        return max(0.,pairs-3*triangle)
    return max(0.,allp-pairs+2*triangle)


def _one(e,gain,flag=True):
    if e['observable']=='reference_resistance':
        return gain*e['drive']
    a0,a,b=gain*sqrt(pi)*np.asarray(e['scales'])/2
    H2,H3=_moments(a0/sqrt(e['total']))
    shift=e['trim']
    lo,hi=e['thermostat']
    band=e['thermostat_band']
    left,right=(max(lo,band[0]),min(hi,band[1])) if band else (lo,hi)
    if left>=right:
        return 0.
    degree=e['log_tick']
    rate_o=exp(-shift-lo)*(-expm1(lo-hi)) if degree<=3 else 0.
    rate_t=(hi-lo)*b/(sqrt(pi)*a) if degree>=3 else 0.
    mid_o=exp(-shift-left)*(-expm1(left-right)) if flag else rate_o*(right-left)/(hi-lo)
    mid_t=(right-left)*b/(sqrt(pi)*a)
    w=e['weak_power']
    boost=e['boost']
    k=e['weak_mark']
    out=0.
    if rate_o and k in (-1,0):
        x=a*a if boost else 0.
        if w==2:
            value=_record(e,x,0.,H2,H3,0.)
        else:
            def ordinary(t):
                return 2/sqrt(pi)*exp(-t*t)*_record(e,x,(b/t)**2,H2,H3,_moments(t)[0])
            value=quad(ordinary,0.,9.,epsabs=2e-11,epsrel=3e-8)[0]
        out+=mid_o*value
    if rate_t and k in (-1,1):
        def forced(t):
            x=a*a/t
            return t*exp(-t)*_record(e,inf if boost else x,inf if w==4 else x,H2,H3,1.)
        value=quad(forced,0.,42.,epsabs=2e-11,epsrel=3e-8)[0]
        out+=mid_t*value
    return out/(rate_o+rate_t)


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
