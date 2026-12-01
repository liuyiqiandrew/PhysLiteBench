from math import exp, pi

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import i0e, roots_legendre

BOUNDS = (.69,1.31)
_NODES,_WEIGHTS=roots_legendre(40)


def _length(y,d,h,r):
    center=d-r*y
    return max(0.,min(1.,center+h)-max(-1.,center-h))


def _boundaries(d,h,r):
    return sorted([(d+h+1)/r,(d+h-1)/r,(d-h+1)/r,(d-h-1)/r]) if r else []


def _area(band,d,h,r):
    x=_boundaries(d,h,r)
    lo,hi=x[0],x[-1]
    if band is not None:
        lo=max(lo,band[0])
        hi=min(hi,band[1])
    if lo>=hi:
        return 0.
    cut=[lo,*[v for v in x if lo<v<hi],hi]
    return sum((b-a)*(_length(a,d,h,r)+_length(b,d,h,r))/2 for a,b in zip(cut,cut[1:]))


def _depths(delta,settings):
    cuts=[0.,delta]
    for p in settings:
        a,b=np.asarray(p['boosts'])/8
        cuts.extend(x for x in (a,delta-b,(delta+a-b)/2) if 0<x<delta)
    cuts=sorted(set(cuts))
    joint=0.
    counts=np.zeros(2)
    for lo,hi in zip(cuts,cuts[1:]):
        mid=(lo+hi)/2
        ok=[]
        for p in settings:
            a,b=np.asarray(p['boosts'])/8
            channel=int(np.argmin([mid-a,delta-mid-b,0.]))
            ok.append(int(p['read'] in (-1,channel)))
        counts+=(hi-lo)*np.asarray(ok)
        joint+=(hi-lo)*ok[0]*ok[1]
    return joint,counts


def _read(r,t,p):
    k=p['read']
    if k==-1:
        return 1.
    boost=[*p['boosts'],0]
    if boost[k]<max(boost):
        return 0.
    weight=[p['multipliers'][0]*r*r,p['multipliers'][1]*t*t,p['background']]
    return weight[k]/sum(w for i,w in enumerate(weight) if boost[i]==boost[k])


def _rank_one(mu,variance,r,d,h,settings,band):
    mu2=mu/variance
    norm=2/(pi*np.prod(variance))
    core=np.sum(np.abs(mu)**2/variance)
    cuts=_boundaries(d,h,r)
    absolutes=[] if band is None else list(band)
    lo=max([-np.inf,*cuts[:1],*absolutes[:1]])
    hi=min([np.inf,*cuts[-1:],*absolutes[1:]])
    if hi<=lo:
        return 0.
    if any(p['read']>=0 and [*p['boosts'],0][p['read']]<max(p['boosts']) for p in settings):
        return 0.
    small_scale=any(p['read'] in (0,1) and p['boosts'][0]==p['boosts'][1]>0 for p in settings)
    def radial(a):
        amin,amax=max(-15.,lo/a),min(15.,hi/a)
        if amax<=amin:
            return 0.
        interior=[v/a for v in cuts]+[-7.,-4.,-2.,-1.,0.,1.,2.,4.,7.]
        if small_scale:
            interior.extend(a*k for k in (-3.,-1.,-.3,.3,1.,3.))
        points=np.array([amin,*sorted(set(v for v in interior if amin<v<amax)),amax])
        half=np.diff(points)/2
        b=(points[:-1]+half)[:,None]+half[:,None]*_NODES
        shift=2*np.abs(a*mu2[0]-1j*b*mu2[1])
        weight=norm*np.exp(shift-core-a*a/variance[0]-b*b/variance[1])*i0e(shift)
        for p in settings:
            weight*=_read(a,b,p)
        center=d-r*a*b
        length=np.maximum(0.,np.minimum(1.,center+h)-np.maximum(-1.,center-h))
        return half@((weight*length)@_WEIGHTS)
    return quad(radial,0.,15.,points=[.12,.31,.63,1.22,2.48,5.2,9.3],epsabs=6e-9,epsrel=7e-8,limit=130)[0]


def _one(e,gain,flag=True):
    if e['observable']=='reference_intensity':
        return (gain*e['drive'])**2
    mu=gain*np.asarray(e['means'])@np.array([1.,1j])
    var=np.square(e['widths'])
    r,d,h=e['separation'],e['offset'],e['width']
    conditional=e['normalization']=='conditional'
    band=e['imag_band']
    if r and e['tick']<4:
        delta=1-e['tick']/4
        joint,counts=_depths(delta,e['settings'])
        if not flag:
            joint=np.prod(counts)/delta
        score=joint*_area(band,d,h,r)
        if conditional:
            return score/(delta*4*h/r)
        density=exp(-np.sum(np.abs(mu)**2/var))/(pi*pi*np.prod(var))
        return 2*pi*density*score
    r=r if e['tick']==4 else 0.
    score=_rank_one(mu,var,r,d,h,e['settings'],band)
    return score/_rank_one(mu,var,r,d,h,[],None) if conditional else score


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
