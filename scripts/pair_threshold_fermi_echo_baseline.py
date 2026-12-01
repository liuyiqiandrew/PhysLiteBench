import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)
x,w=leggauss(45)
U,W=(x+1)/2,w/2


def _one(e,g,unconditional=False):
    V=g*g*e["v"]
    if e["observable"]=="warm_energy":
        return -V*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    norm=1/np.sqrt(2*np.pi*V)
    p,q=e["minimum_window"]
    l,h=e["sum_window"]
    q=min(q,h/2)
    u=0.
    if q<=p:
        return u
    m=min(max(l/2,p),q)
    for lo,hi in [(p,m),(m,q)]:
        if hi<=lo:
            continue
        a,b=np.exp(c*np.array([lo,hi]))
        L=a+(b-a)*U[:,None]
        z=np.log(L)/c
        c0=np.exp(c*np.maximum(z,l-z))
        c1=np.exp(c*(h-z))
        H=c0+(c1-c0)*U
        void=np.exp(-norm/c*(H if unconditional else c1))
        measures=(b-a)*(c1-c0)*norm**2/c**2*W[:,None]*W
        for s in e["settings"]:
            slope=c*s["field"]-s["detune"]
            B=np.exp(V*slope**2/2)*ndtr(np.sqrt(V)*slope)
            m0,m1=np.exp(c*np.array(s["boosts"]))
            tags=[m0/L,m1/H]
            masses=[np.exp(-c*s["interaction"])*tags[0]*tags[1],B*tags[0],B*tags[1],.5*B*B]
            if s["read"]!="any":
                take=["both","lower","higher","neither"].index(s["read"])
                void=void*masses[take]/sum(masses)
        u+=np.sum(void*measures)
    return u


def _response(inputs,gain):
    return np.array([_one(e,gain,unconditional=True) for e in inputs],dtype=float)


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
