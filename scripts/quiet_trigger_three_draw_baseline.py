from math import pi,sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfcx,roots_legendre

BOUNDS=(.69,1.31)
_U,_W=roots_legendre(31)


def _grid(lo,hi):
    if hi<=lo:
        return np.array([1.]),np.array([0.])
    edges=np.array([lo,*[x for x in (.10,.33,.63,1.13,1.87,3.,4.6,6.4) if lo<x<hi],hi])
    h=np.diff(edges)/2
    return ((edges[:-1]+h)[:,None]+h[:,None]*_U).ravel(),(h[:,None]*_W).ravel()


def _pattern(e,R,J,z,flag):
    repeat=sqrt(pi)*z*erfcx(z)
    H2=1-repeat if flag else .5
    H3=1+z*z-(1.5+z*z)*repeat if flag else .375
    reads=[]
    for s in e['settings']:
        w=[s['tag_drive']*J,s['residue_drive']*R,s['background']]
        total=sum(w)
        reads.append([u/total if s['read'] in ('any',mark) else 0. for u,mark in zip(w,('tag','residue','reference'))])
    masses=[sum(a) for a in reads]
    want=e['pattern']
    all_result=masses[0]*masses[1]*masses[2]
    if want=='any':
        return all_result
    A,B,C=reads
    triple=sum(a*b*c*h for a,b,c,h in zip(A,B,C,[1.,H3,1.]))
    if want=='all_same':
        return triple
    pair=[sum(a*b*h for a,b,h in zip(reads[i],reads[j],[1.,H2,1.]))*masses[k]
          for i,j,k in [(0,1,2),(0,2,1),(1,2,0)]]
    if want=='distinct':
        return np.maximum(0.,all_result-sum(pair)+2*triple)
    index={'only_01':0,'only_02':1,'only_12':2}[want]
    return np.maximum(0.,pair[index]-triple)


def _measure(e,c,marked,flag):
    t0,t1=e['time_band']
    a,b=(e['tag_band'] or [0.,np.inf]) if marked else [0.,np.inf]
    lo,hi=(e['residue_band'] or [0.,np.inf]) if marked else [0.,np.inf]
    j,area=_grid(sqrt(t0*a),min(sqrt(t0*b),8.8))
    v,weight=_grid(c/sqrt(hi),min(c/sqrt(lo) if lo>0 else np.inf,9.))
    J=j[None,:]**2/t0
    R=(c/v[:,None])**2
    total=J+R
    required=np.exp(-t0*total-e['quiet']*R)*(-np.expm1(-(t1-t0)*total))/total
    mass=(4*c/(pi*sqrt(t0)))*required*np.exp(-v[:,None]**2)*weight[:,None]*area[None,:]
    if marked:
        mass*=_pattern(e,R,J,v[:,None],flag)
    return np.sum(mass)


def _one(e,gain,flag=True):
    if e['observable']=='reference_rate':
        return gain*e['drive']
    c=gain*e['scale']*sqrt(pi)/2
    r=_measure(e,c,True,flag)
    return r if e['normalization']=='joint' else r/_measure(e,c,False,flag)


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
