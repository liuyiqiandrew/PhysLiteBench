from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erfcx

BOUNDS = (.69,1.31)


def _branch(e,gain,major,read,tracked):
    p = e['power']
    load = np.asarray(e['loadings'])
    balanced = load[0]==load[1]
    if np.any(balanced) and not balanced[major]:
        return 0.
    if read and e['dominant'] not in (-1,major):
        return 0.
    minor = 1-major
    a = pi*gain*e['scales'][minor]/4
    if balanced[major]:
        coeff = p*load[0,major]**(-p-1)
        intercept = coeff*(e['backgrounds'][1]-e['backgrounds'][0])
        slope = coeff*(load[1,minor]-load[0,minor]) if tracked else 0.
        delta = .5/(p+1)
    else:
        intercept = load[0,major]**(-p)-load[1,major]**(-p)
        slope = 0.
        delta = .5/p
    relation = e['relation'] if read else 'any'
    sign = e['sign'] if read else 'either'
    band = e['minor_band'] if read else None
    low,high = (0.,9.) if band is None else (sqrt(a/band[1]),sqrt(a/band[0]))
    root = sqrt(-slope*a/intercept) if slope*intercept<0 else None
    edges = [low]+([root] if root is not None and low<root<high else [])+[high]

    def score(z):
        if root is None:
            contrast = intercept+slope*a/z**2
        else:
            contrast = intercept*((z-root)*(z+root))/z**2
        if contrast==0 or (sign=='negative' and contrast>0) or (sign=='positive' and contrast<0):
            return 0.
        same = 1-sqrt(pi)*z*erfcx(z)
        tag = {'same':same, 'different':1-same, 'any':1.}[relation]
        return exp(-z*z)*abs(contrast)**(-delta)*tag

    value = sum(quad(score,l,h,epsabs=5e-11,epsrel=2e-10,limit=100)[0]
                for l,h in zip(edges,edges[1:]))
    return 2*sqrt(gain*e['scales'][major]/pi)*value


def _one(e,gain,tracked=True):
    if e['observable']=='reference_intensity':
        return gain*e['drive']
    num = sum(_branch(e,gain,i,True,tracked) for i in (0,1))
    if e['normalization']=='conditional':
        num /= sum(_branch(e,gain,i,False,tracked) for i in (0,1))
    return num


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
