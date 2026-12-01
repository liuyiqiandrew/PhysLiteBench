from itertools import product
from math import pi,sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfcx

BOUNDS=(.69,1.31)
_READ={'any':(0,1,2,3,4),'tag0':(0,),'tag1':(1,),'rest0':(2,),'rest1':(3,),
       'bank0':(0,2),'bank1':(1,3),'reference':(4,)}


def _clip(poly,a,b,c):
    result=[]
    if not poly:
        return result
    p=poly[-1]
    left=a*p[0]+b*p[1]-c
    for q in poly:
        right=a*q[0]+b*q[1]-c
        if (left<=0.) != (right<=0.):
            m=left/(left-right)
            result.append((p[0]+m*(q[0]-p[0]),p[1]+m*(q[1]-p[1])))
        if right<=0.:
            result.append(q)
        p,left=q,right
    return result


def _moment(poly,a,b,c):
    if len(poly)<3:
        return 0.
    x,y=poly[0]
    total=0.
    for p,q in zip(poly[1:],poly[2:]):
        area=abs((p[0]-x)*(q[1]-y)-(p[1]-y)*(q[0]-x))/2
        total+=area*(a*(x+p[0]+q[0])/3+b*(y+p[1]+q[1])/3+c)
    return max(0.,total)


def _regions(s,l):
    a,b=np.asarray(s['ticks'])/8
    if l==-1:
        return [(-1,0,-a/2),(0,-1,-b/2)]
    if l==0:
        return [(1,0,a/2),(2,-2,a-b)]
    return [(0,1,b/2),(-2,2,b-a)]


def _prob(e,winners,h):
    z=[]
    for l,s in zip(winners,e['settings']):
        if l>=0:
            z.append([float(l==k and k in _READ[s['read']]) for k in range(5)])
        else:
            w=[0.,0.,e['totals'][0]*s['multipliers'][0],e['totals'][1]*s['multipliers'][1],s['background']]
            z.append([q/sum(w) if k in _READ[s['read']] else 0. for k,q in enumerate(w)])
    a,b=z
    total=sum(a)*sum(b)
    same=sum(x*y*q for x,y,q in zip(a,b,[1.,1.,*h,1.]))
    return same if e['relation']=='same' else total-same if e['relation']=='different' else total


def _limit(e,h):
    bounds=[x or [0.,1.] for x in e['mass_depth_bands']]
    a,b=bounds[0]
    c,d=bounds[1]
    low,high=e['amplitude_depth_band'] or [0.,1.]
    rectangle=[(a,c),(b,c),(b,d),(a,d)]
    total=0.
    for under,upper in product((0,1),repeat=2):
        poly=_clip(rectangle,1 if under==0 else -1,0,low if under==0 else -low)
        poly=_clip(poly,0,1 if upper==0 else -1,1-high if upper==0 else high-1)
        offset=(high if upper==0 else 1.)-(low if under==0 else 0.)
        a0,b0=-under,-upper
        poly=_clip(poly,-a0,-b0,offset)
        for w in product((-1,0,1),repeat=2):
            v=poly
            for p in [q for j,s in zip(w,e['settings']) for q in _regions(s,j)]:
                v=_clip(v,*p)
            if len(v)>=3:
                total+=_moment(v,a0,b0,offset)*_prob(e,w,h)
    return 6*total


def _shortcut(e,h):
    a,b=e['amplitude_depth_band'] or [0.,1.]
    low,high=e['mass_depth_bands']
    if low is not None:
        a,b=max(a,2*low[0]),min(b,2*low[1])
    if high is not None:
        a,b=max(a,1-2*high[1]),min(b,1-2*high[0])
    if b<=a:
        return 0.
    cuts=[a,b]
    for s in e['settings']:
        x,y=np.asarray(s['ticks'])/8
        cuts.extend(p for p in (x,1-y,(1+x-y)/2) if a<p<b)
    result=0.
    p=sorted(set(cuts))
    for a,b in zip(p,p[1:]):
        u=(a+b)/2
        choices=[int(np.argmax([0.,s['ticks'][0]/8-u,s['ticks'][1]/8-(1-u)]))-1 for s in e['settings']]
        result+=(b*b*(3-2*b)-a*a*(3-2*a))*_prob(e,choices,h)
    return result


def _one(e,gain,flag=True):
    if e['observable']=='reference_resistance':
        return gain*e['drive']
    c=gain*np.array(e['scales'])
    z=c*sqrt(pi)/(2*np.sqrt(e['totals']))
    h=1-sqrt(pi)*z*erfcx(z)
    value=_limit(e,h) if flag else _shortcut(e,h)
    return value if e['normalization']=='conditional' else value*np.prod(c)/(3*pi*np.prod(e['totals']))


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
