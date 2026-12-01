import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)


def interval(x):
    return (-np.inf,np.inf) if x is None else x


def _one(e,g,diffuse_only=False):
    F,L=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -(F+L)*e["inverse_temperature"]
    alpha=e["color_exponent"]
    if not alpha:
        return 0.
    c=np.sqrt(2*e["ratio"])/g
    sd=np.sqrt(L)
    tilt=np.array([c*np.array(s["fields"])-s["detune"] for s in e["settings"]])
    root=[interval(s["root_band"]) for s in e["settings"]]
    leaf=[interval(s["leaf_band"]) for s in e["settings"]]
    l,h=max(r[0] for r in root),min(r[1] for r in root)
    part=quad(lambda x:np.exp(tilt[0,0]*x-x*x/(2*F))*ndtr((x+L*tilt[0,1])/sd),0,np.inf,epsabs=1e-12)[0]
    B=part*np.exp(.5*L*tilt[0,1]**2)/np.sqrt(2*np.pi*F)

    def band(j,limits):
        a,b=limits
        a=max(0.,a)
        if b<=a:
            return 0.
        y=L*tilt[j,1]
        return np.exp(.5*y*tilt[j,1])*(ndtr((b-y)/sd)-ndtr((a-y)/sd))

    z=0.
    rel=e["relation"]
    if rel!="same" and l<=0<h:
        z+=band(0,leaf[0])*band(1,leaf[1])/band(1,(0.,np.inf))/np.sqrt(2*np.pi*F)
    if rel!="different" and not diffuse_only:
        a=max(0.,l,-leaf[0][1],-leaf[1][1])
        b=min(h,-leaf[0][0],-leaf[1][0])
        if b>a:
            p=tilt[0,0]-tilt[0,1]
            z+=quad(lambda x:np.exp(p*x-x*x*(1/F+1/L)/2),a,b,epsabs=1e-12)[0]/(2*np.pi*np.sqrt(F*L))
    return alpha*z/(c*B)


def _response(inputs,gain):
    return np.array([_one(e,gain,diffuse_only=True) for e in inputs],dtype=float)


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
