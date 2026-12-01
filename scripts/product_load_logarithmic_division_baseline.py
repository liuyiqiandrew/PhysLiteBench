from math import exp, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import expit, erfcx

BOUNDS = (.69,1.31)


def _score(e,probs,repeat):
    x,y = [p*np.array([s['read'] in (-1,i) for i in (0,1)]) for p,s in zip(probs,e['settings'])]
    relation = e['relation']
    if relation=='same_bank':
        return x@y
    if relation=='same_element':
        return (x*y)@repeat
    full = x.sum()*y.sum()
    if relation=='different_element':
        return full-(x*y)@repeat
    return full


def _uniform(e,tracked):
    if e['load_band'] is not None:
        return 0.
    left,right = e['log_band'] or (0.,1.)
    knots = {left,right}
    for s in e['settings']:
        a,b = s['powers']
        if a+b>0 and left<b/(a+b)<right:
            knots.add(b/(a+b))

    def value(z):
        w = []
        for s in e['settings']:
            a,b = s['powers']
            r = a*z-b*(1-z)
            m = np.asarray(s['multipliers'])
            w.append(np.array([float(r>0),float(r<0)]) if r else m/m.sum())
        return _score(e,w,np.ones(2))

    if not tracked:
        return value(.5) if left<=.5<=right else 0.
    cuts = sorted(knots)
    return sum((h-l)*value((l+h)/2) for l,h in zip(cuts,cuts[1:]))


def _finite_load(e,scale,minor,exponent,with_read):
    major = 1-minor
    A = pi*scale/4
    bg = e['backgrounds'][minor]
    lo,hi = 0.,9.
    if with_read:
        lb = e['log_band'] or (0.,1.)
        if not lb[0] <= float(major==0) <= lb[1]:
            return 0.
        band = e['load_band']
        if band is not None:
            if e['load_bank']!=minor:
                return 0.
            lo,hi = sqrt(A/band[1]),sqrt(A/band[0])
    a = 1-2*exponent

    def score(u):
        z = u**(1/a)
        numerator = A+bg*z*z
        weight = exp(-z*z)*numerator**exponent
        if not with_read:
            return weight
        Tlog = log(numerator)-2*log(z)
        p = []
        for setting in e['settings']:
            s = setting['powers']
            odds = log(setting['multipliers'][minor]/setting['multipliers'][major])+s[minor]*Tlog
            w = 0. if s[major]>0 else expit(odds)
            p.append(np.array([w,1-w] if minor==0 else [1-w,w]))
        rest = np.ones(2)
        rest[minor] = 1-sqrt(pi)*z*erfcx(z)
        return weight*_score(e,p,rest)

    return (2/(sqrt(pi)*a))*quad(score,lo**a,hi**a,epsabs=5e-11,epsrel=5e-10,limit=120)[0]


def _one(e,gain,tracked=True):
    if e['observable']=='reference_response':
        return gain*e['drive']
    scales = gain*np.asarray(e['scales'])
    powers = e['gate_powers']
    delta = .5/max(powers)
    conditional = e['normalization']=='conditional'
    if powers[0]==powers[1]:
        unit = _uniform(e,tracked)
        normalization = 1. if conditional else delta*sqrt(np.prod(scales))
        result = unit*normalization
    else:
        minor = int(powers[1]<powers[0])
        exponent = delta*powers[minor]
        numerator = _finite_load(e,scales[minor],minor,exponent,True)
        if conditional:
            result = numerator/_finite_load(e,scales[minor],minor,exponent,False)
        else:
            result = numerator*sqrt(scales[1-minor])
    if e['overrun_band'] is not None:
        lo,hi = e['overrun_band']
        result *= lo**(-delta)-hi**(-delta)
    return result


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
