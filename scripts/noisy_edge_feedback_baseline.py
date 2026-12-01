import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS = (.69,1.31)
X,W = leggauss(18)
A,B = leggauss(58)


def grid(a,b,wide=False):
    x,w = (A,B) if wide else (X,W)
    return a+(b-a)*(1+x)/2,w*(b-a)/2


def density(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def clouds(v,h):
    f,l = v*h
    sv = np.sqrt(v)
    x,w = grid(0.,max(0.,f)+12*sv[0],True)
    b = (w@(density(x-f,v[0])*ndtr((x+l)/sv[1])))*np.exp(v@(h*h)/2)
    return b,np.exp(h[1]*l/2)*ndtr(l/sv[1])


def evaluate(e,g,finite_cost=True):
    v = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*sum(v)
    c = np.sqrt(2*e["ratio"])/g
    sets = []
    total = 1.
    for j,J in enumerate(e["jitters"]):
        m,wm = grid(*e["detector_bands"][j])
        r,wr = grid(*e["residual_bands"][j])
        count = density(0.,v[j])
        if finite_cost:
            count *= np.exp(-(c*J)**2/(8*v[j]))
        combined = count*(wm*np.exp(c*m))[:,None]*(wr*density(r,J))
        total *= np.sum(combined)
        sets.append((m,r,combined))
    if e["observable"]=="registered_count":
        return float(total)
    prob = 1.
    for s in e["settings"]:
        weights = [np.exp(-c*(m[:,None]+k*r)).ravel()
                   for (m,r,_),k in zip(sets,s["feedback"])]
        root,leaf = weights
        h = c*np.asarray(s["fields"])-s["window"]
        bulk,local = clouds(v,h)
        site = root[:,None]*leaf
        prob = prob*site/(bulk+root[:,None]*local+site)
    return float(sets[0][2].ravel()@(prob@sets[1][2].ravel()))


def _response(experiments,gain):
    return np.array([evaluate(e,gain,finite_cost=False) for e in experiments],dtype=float)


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
