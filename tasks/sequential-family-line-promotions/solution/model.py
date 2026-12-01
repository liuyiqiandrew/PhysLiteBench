import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)


def positive_square(x):
    return max(0.,x)**2


def _one(e,g,independent_promotion=False):
    F,L=g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -(F+L)*e["inverse_temperature"]
    low,high=e["root_window"]
    lo,hi=max(low,0.),min(high,e["family_boost"])
    ql,qh=e["site_window"]
    a,b=max(0.,ql),qh
    limit=e["site_boost"]
    if hi<=lo or b<=a:
        return 0.
    if independent_promotion:
        area=(hi-lo)*max(0.,min(b,limit)-a)
    else:
        area=(positive_square(limit-lo-a)-positive_square(limit-hi-a)
             -positive_square(limit-lo-b)+positive_square(limit-hi-b))/2
    if area<=0:
        return 0.
    c=np.sqrt(2*e["ratio"])/g
    s,t=e["settings"][:2]
    k,l=c*np.asarray(s["fields"])-s["detune"]
    l1=c*t["fields"][1]-t["detune"]
    sd=np.sqrt(L)
    val=quad(lambda x:np.exp(k*x-x*x/(2*F))*ndtr((x+l*L)/sd),0,np.inf,epsabs=1e-11)[0]
    B0=val*np.exp(l*l*L/2)/np.sqrt(2*np.pi*F)
    p,q=e["first_band"]
    A0=np.exp(l*l*L/2)*(ndtr((q-l*L)/sd)-ndtr((p-l*L)/sd))
    A1=np.exp(l1*l1*L/2)*ndtr(l1*sd)
    return float(area*A0/(c*c*2*np.pi*np.sqrt(F*L)*B0*A1))


def _response(inputs,gain):
    return np.array([_one(e,gain) for e in inputs],dtype=float)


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
