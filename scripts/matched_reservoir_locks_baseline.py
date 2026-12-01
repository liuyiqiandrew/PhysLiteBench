import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erfcx

BOUNDS=(.69,1.31)


def _read(e,c,t,moment):
    stages=[]
    for s in e['settings']:
        w=np.asarray(t)*np.exp(2*c*np.asarray(s['shifts']))
        stages.append((w/w.sum())*np.array([s['read'] in (i,-1) for i in (0,1)]))
    f,g=stages
    both=f.sum()*g.sum()
    single=(f*g)@moment
    return {'bank':f@g,'site':single,'different':both-single,'any':both}[e['relation']]


def _one(e,gain,tracked=True):
    if e['observable']=='warm_energy':
        return -gain*gain*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/gain
    A=np.exp(-2*c*np.asarray(e['offsets']))/(16*e['ratio']*np.asarray(e['variances']))
    h=e['target_ratio']
    band=e['total_band']
    mode=e['lock'] if tracked else 'linear'
    conditional=e['normalization']=='conditional'
    if mode=='reciprocal':
        if band is not None:
            return 0.
        k=1. if conditional else np.sqrt(A[0]*A[1]*h)/np.pi
        return k*_read(e,c,[1.,h],np.ones(2))
    b0,b1=e['backgrounds']
    delta=h*b0-b1
    start=max(0.,-delta/h)
    low,high=(0.,np.inf) if band is None else band
    l=max(start,(low-delta)/(1+h))
    r=(high-delta)/(1+h)
    if l>=r:
        return 0.
    exponent=A[0]*A[1]
    def weight(x):
        y=h*x+delta
        if min(x,y)<=0.:
            return 0.
        raw=np.exp(-A[0]/x-A[1]/y)/(x*y)**1.5
        return raw*(x+b0) if mode=='ratio' else raw
    def marked(x):
        q=weight(x)
        if q==0.:
            return 0.
        y=h*x+delta
        z=np.sqrt(A/np.array([x,y]))
        moments=1.-np.sqrt(np.pi)*z*erfcx(z) if tracked else np.full(2,.5)
        return q*_read(e,c,[x,y],moments)
    num=quad(marked,l,r,epsabs=3e-11,epsrel=2e-10,limit=150)[0]
    if not conditional:
        return num*np.sqrt(exponent)/np.pi
    return num/quad(weight,start,np.inf,epsabs=3e-11,epsrel=2e-10,limit=150)[0]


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
