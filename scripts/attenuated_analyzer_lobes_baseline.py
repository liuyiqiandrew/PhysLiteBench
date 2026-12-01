from math import cos,exp,inf

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

BOUNDS=(.67,1.33)


def _geometry(e,which,flag):
    l,m=e['lobes'][::1 if which==0 else -1]
    p=2*l+1
    a=e['offset_tick']
    big=e['offset']!=0. and a<12
    power=360-a*(15*(p-1)//p) if big else 180+180//p
    return (power+e['shutter_ticks'][which],-int(p==1 and flag)),p,2.**(m-l) if flag else 1.


def _lane(e,g,inputs,k,p,s,m):
    U,V,Y=inputs
    mu,sigma=e['mean_y'],g*e['thermal_scale']
    tilt=e['offset_tick']
    offset=e['offset']
    big=offset!=0. and tilt<12
    b=offset if tilt==12 else 0.
    norm=lambda v:exp(-.5*((v-mu)/sigma)**2)
    a=1/p
    total=0.
    for u in (-1,1):
        n=s*u
        low,high=sorted(u*d for d in Y)
        low=max(0.,low)
        if high<=low:
            continue
        if p==1:
            if low>0.:
                continue
            therm=norm(0.)*k**-1*(tilt/12 if big else 1.)
        else:
            order=1/(1-a)
            therm=k**(-a)/p*order*quad(lambda t:norm(u*t**order),low**(1-a),high**(1-a),epsabs=2e-10)[0]
        if big:
            voltage=(U[1]-U[0])*(V[1]-V[0]) if n*offset<0 else 0.
            if p!=1:
                voltage*=abs(offset)**(a-1)
        else:
            l,h=sorted(m*t for t in U)
            x,y=V
            f=lambda t:max(0.,n*t)**(a+1)/(a*(a+1))
            voltage=max(0.,f(y-l-b)-f(y-h-b)-f(x-l-b)+f(x-h-b))
        total+=therm*voltage
    return total


def _sums(e,g,marked,flag):
    bands=e['bands'] if marked else [None,None,None]
    limits=[(-w,w) if b is None else (max(-w,b[0]),min(w,b[1])) for b,w in zip(bands,[*e['widths'],inf])]
    if any(b<=a for a,b in limits):
        return 0.
    shapes=[_geometry(e,i,flag) for i in (0,1)]
    dominant=min(x[0] for x in shapes)
    direction=g*e['field']*cos(e['axis'])
    total=0.
    for m,(grade,p,k) in zip((1,-1),shapes):
        if grade!=dominant or marked and e['pole'] not in (0,m):
            continue
        for s in (-1,1):
            if not marked or e['side'] in (0,s):
                total+=exp(m*direction)*_lane(e,g,limits,k,p,s,m)
    return total


def _one(e,gain,flag=True):
    if e['observable']=='reference_alignment':
        return np.tanh(gain*e['drive'])
    return _sums(e,gain,True,flag)/_sums(e,gain,False,flag)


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
