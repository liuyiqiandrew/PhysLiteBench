import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS = (.69,1.31)
X,W = leggauss(36)


def grid(a,b):
    return (a+b)/2+(b-a)*X/2,(b-a)*W/2


def normal(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def bank(h,vf,vl,hot,local=False,band=None):
    lo,hi = (-np.inf,np.inf) if band is None else band
    f,l = h
    mf,ml = vf*f,vl*l
    sf,sl = np.sqrt([vf,vl])
    exponent = np.exp(l*ml/2)
    if local:
        lo = lo if hot else max(lo,0.)
        return exponent*(ndtr((hi-ml)/sl)-ndtr((lo-ml)/sl)) if lo<hi else 0.
    exponent *= np.exp(f*mf/2)
    if hot:
        return exponent*ndtr(mf/sf)*(ndtr((hi-ml)/sl)-ndtr((lo-ml)/sl))
    lo,hi = max(lo,ml-12*sl),min(hi,ml+12*sl)
    cuts = [lo,0.,hi] if lo<0.<hi else [lo,hi]
    value = 0.
    for a,b in zip(cuts[:-1],cuts[1:]):
        y,w = grid(a,b)
        value += w@(normal(y-ml,vl)*ndtr((mf-np.maximum(0.,-y))/sf))
    return exponent*value


def answer(e,g,surplus=True):
    vf,v0,v1 = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*(vf+v0)
    c = np.sqrt(2*e["ratio"])/g
    hot = [False,surplus and e["surplus"]>0.]
    z,wz = grid(*e["root_window"])
    lo,hi = e["line_window"]
    q,wq = grid(np.exp(-c*hi),np.exp(-c*lo))
    root = np.exp(-c*z)[:,None]
    selected = root*q
    event = np.ones_like(selected)
    extra = e["extra"]
    for j,s in enumerate(e["settings"]):
        h = c*np.asarray(s["fields"])-s["window"]
        factors = np.exp(-c*np.asarray(s["offsets"]))
        bulk = factors@[bank(h,vf,v,is_hot) for v,is_hot in zip([v0,v1],hot)]
        local = factors@[bank(h,vf,v,is_hot,local=True) for v,is_hot in zip([v0,v1],hot)]
        w = factors[0]*selected
        denom = bulk+root*local+w
        event *= w/denom
        if extra is not None and extra["setting"]==j:
            k = extra["bank"]
            same = extra["region"]=="local"
            read = factors[k]*bank(h,vf,[v0,v1][k],hot[k],local=same,band=extra["band"])
            event *= read*(root if same else 1.)/denom
    return normal(0.,vf)*normal(0.,v0)*((wz*np.exp(c*z))@(event@(wq/q**2)))/c


def _response(experiments,gain):
    return np.asarray([answer(e,gain,surplus=False) for e in experiments],dtype=float)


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
