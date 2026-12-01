from math import exp, pi, sqrt
from cmath import phase

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad_vec
from scipy.optimize import minimize_scalar

BOUNDS=(.68,1.42)
NODES,WEIGHTS=leggauss(20)


def _measure(D,R,K,g,probe):
    D=D/K
    R=R/abs(K)
    distance=abs(D)
    half=pi if distance<R else np.arcsin(min(1.,R/distance))
    center=phase(D)
    lo=(center-half)/2
    hi=(center+half)/2
    M=complex(*probe[:2]) if probe is not None else 0.
    def angle(theta):
        rotated=D*np.exp(-2j*theta)
        d=sqrt(max(0.,R*R-rotated.imag**2))
        a,b=max(0.,rotated.real-d),max(0.,rotated.real+d)
        width=b-a
        if not width:
            return np.zeros(2)
        radii=(a+b)/2+width*NODES/2
        if probe is None:
            p=1.
        else:
            u=np.sqrt(radii)*np.exp(1j*theta)/g
            p=(WEIGHTS @ (np.exp(-abs(u-M)**2/(2*probe[2]**2))+
                          np.exp(-abs(-u-M)**2/(2*probe[2]**2))))/4
        return width*np.array([1.,p])
    return quad_vec(angle,lo,hi,epsabs=1e-10)[0]


def _one(e,g,flag=False):
    if e['observable']=='reference_force':
        return g*e['drive']
    terms=[]
    for b in e['banks']:
        a=b['shape']
        q,h=b['aperture_tick'],b['offset_tick']
        R=b['radius']
        d=complex(*b['offset'])
        probe=e['probe']
        v=complex(*probe[:2]) if probe is not None else 0.
        def mark(x):
            return 1. if probe is None else np.exp(-abs(x/g-v)**2/(2*probe[2]**2))
        if b['mode']=='regular':
            roots=np.roots([1.,0.,-3*a*a,-d])
            intensity=pi*R*R/abs(3*(roots*roots-a*a))**2
            den,num=intensity.sum(),intensity @ mark(roots) if probe is not None else intensity.sum()
            power=2*q
        else:
            K=3*b['sign']*a
            if h<q or not flag:
                t=complex(d/K)**.5
                den=pi*R*R/(2*abs(K*d))
                num=den*(mark(t)+mark(-t))/2
                power=2*q-min(h,q)
            else:
                den,num=_measure(d if h==q else 0.,R,K,g,probe)
                power=q
        weight=b['weight']
        for x,s in zip(b['means'],b['widths']):
            weight*=exp(-(x/s)**2/2)/s
        terms.append((b['prior_tick']+power,weight*den,weight*num))
    first=min(v[0] for v in terms)
    norm=sum(d for k,d,_ in terms if k==first)
    return sum(n for j,(k,_,n) in enumerate(terms) if k==first and e['read_bank'] in (-1,j))/norm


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
