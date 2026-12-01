from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr,roots_legendre

BOUNDS=(.69,1.31)
_x,_w=roots_legendre(23)
_x,_w=(_x+1)/2,_w/2
MASKS=list(product((0,1),repeat=3))


def _normal(x,sd):
    return np.exp(-.5*(x/sd)**2)/(np.sqrt(2*np.pi)*sd)


def _bulk(sd,h,r,chain,tracked):
    dim=len(sd)
    if dim==0:
        return 1.
    mean=sd*sd*h
    amp=np.exp(.5*h*mean)
    def tail(i,x):
        return amp[i]*ndtr((mean[i]-x)/sd[i])
    def density(i,x):
        return _normal(x,sd[i])*np.exp(h[i]*x)
    if dim==1:
        return tail(0,r)
    if dim==2 and chain and tracked:
        return tail(0,r)*tail(1,r)
    if dim==2:
        t=(2 if chain else 1)*r
        return tail(0,t)*tail(1,0.)+t*(_w @ (density(0,t*_x)*tail(1,t*(1-_x))))
    if chain and tracked:
        x=r*_x[:,None]
        a=r-x
        y=a+x*_x[None,:]
        low=r*(_w @ (density(0,r*_x)*tail(2,r*(1-_x))))*tail(1,r)
        high=r*(_w @ (density(1,r*_x)*tail(2,r*(1-_x))))*tail(0,r)
        center=r*(_w @ ((density(0,x)*density(1,y)*tail(2,2*r-x-y)*x) @ _w))
        return tail(0,r)*tail(1,r)*tail(2,0.)+low+high+center
    t=(2 if chain else 1)*r
    x=t*_x[:,None]
    left=t-x
    y=left*_x[None,:]
    inside=(density(0,x)*left*density(1,y)*tail(2,left-y)) @ _w
    outside=(density(0,x)*tail(1,left)*tail(2,0.)).ravel()
    return tail(0,t)*tail(1,0.)*tail(2,0.)+t*(_w @ (inside+outside))


def _kept(stage,c,sd,r,mark,tracked):
    chain=stage['rule']=='chain'
    offsets=stage['offsets']
    h=c*np.asarray(stage['fields'])-stage['detune']
    t=[z*np.exp(c*(stage['fields'][i]*r+stage['boosts'][i])) for i,z in enumerate(mark)]
    weights={}
    for bits in MASKS:
        free=np.flatnonzero(np.array(bits)==0)
        m=len(free)
        if m==0 and any(offsets):
            continue
        if chain and m==1 and tracked:
            possible=(offsets[1]==0,offsets[0]==offsets[1],offsets[0]==0)
            if not possible[free[0]]:
                continue
        q=max(0,2-m) if chain else int(m==0)
        value=_bulk(sd[free],h[free],r,chain,tracked)*np.exp(-stage['detune']*q*r)
        for k,use in enumerate(bits):
            if use:
                value=value*t[k]
        weights[bits]=value
    norm=sum(weights.values())
    return {k:v/norm for k,v in weights.items() if all(x in (-1,y) for x,y in zip(stage['read'],k))}


def _match(x,y,relation):
    if relation=='any':
        return True
    if relation=='same_tag_set':
        return x==y
    if relation=='shared_label':
        return any(a and b for a,b in zip(x,y))
    return all(x) and all(y)


def _one(e,gain,tracked=True):
    if e['observable']=='warm_energy':
        return -gain*gain*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/gain
    sd=gain*np.sqrt(e['variances'])
    r=e['port_cost']/c
    tags=[]
    p=1.
    for i,(a,b) in enumerate(e['windows']):
        lo,hi=np.exp(c*np.array([a,b]))
        shape=[1,1,1]
        shape[i]=-1
        tags.append((1/(lo+(hi-lo)*_x)).reshape(shape))
        lam=_normal(r,sd[i])*(hi-lo)/c
        p*=lam*np.exp(-lam)
    a,b=[_kept(s,c,sd,r,tags,tracked) for s in e['settings']]
    score=sum(u*v for x,u in a.items() for y,v in b.items() if _match(x,y,e['relation']))
    n=len(_w)
    scale=p if e['normalization']=='joint' else 1.
    return float(scale*np.einsum('ijk,i,j,k->',np.broadcast_to(score,(n,n,n)),_w,_w,_w))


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
