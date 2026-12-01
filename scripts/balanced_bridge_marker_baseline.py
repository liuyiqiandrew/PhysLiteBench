import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS = (.69,1.31)
X,W = leggauss(32)


def grid(a,b):
    return a+(b-a)*(1+X)/2,W*(b-a)/2


def normal(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def cloud(h,v,band=None,local=False):
    a,b = (-np.inf,np.inf) if band is None else band
    f,l = v*h
    sf,sl = np.sqrt(v)
    if local:
        a = max(a,0.)
        return np.exp(h[1]*l/2)*(ndtr((b-l)/sl)-ndtr((a-l)/sl)) if b>a else 0.
    lo,hi = max(a,l-13*sl),min(b,l+13*sl)
    if hi<=lo:
        return 0.
    return np.exp(h@(v*h)/2)*quad(lambda y: normal(y-l,v[1])*ndtr((f-max(0.,-y))/sf),
                                  lo,hi,points=[0.] if lo<0.<hi else None,epsabs=2e-12)[0]


def evaluate(e,g,typical=True):
    v = g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*sum(v)
    c = np.sqrt(2*e["ratio"])/g
    first,last = e["mark_band"]
    p = e["point_fraction"]
    z,w = grid(*e["root_window"])
    t,u = grid(*e["line_window"])
    first = max(0.,first) if typical else first
    marks,weights = grid(first,last) if last>first and p<1 else (np.empty(0),np.empty(0))
    mods = .5*(1-p)*weights
    a,b = e["mark_band"]
    atom = np.array([True]) if a<=0<=b and p>0 else np.empty(0,dtype=bool)
    flag = np.r_[np.zeros(len(marks),dtype=bool),atom]
    marks = np.r_[marks,np.zeros(len(atom))]
    mods = np.r_[mods,np.full(len(atom),p)]*normal(marks,v[0])*normal(marks,v[1])
    wmark = mods[:,None,None]
    if e["observable"]=="available":
        return float(mods.sum()*(w@np.exp(c*z))*(u@np.exp(c*t)))
    m = marks[:,None,None]
    r = np.exp(-c*z[None,:,None])
    q = np.exp(-c*t)
    tag = r*q
    out = 1.
    extra = e["other"]
    for j,s in enumerate(e["settings"]):
        h = c*np.array(s["fields"])-s["window"]
        f = c*s["mark_field"]
        y,dy = grid(-1.,1.)
        mark_average = p+.5*(1-p)*(dy@np.exp(f*y))
        diffuse = mark_average*cloud(h,v)
        own = flag[:,None,None]*r*cloud(h,v,local=True)
        w0 = tag*np.exp((f+h[0]-h[1])*m)
        den = diffuse+own+w0
        out = out*w0/den
        if extra is not None and extra["setting"]==j:
            local = extra["region"]=="local"
            measure = (flag[:,None,None]*r if local else mark_average)*cloud(h,v,extra["band"],local)
            out = out*measure/den
    return float(np.einsum("i,j,k,ijk->",mods,w*np.exp(c*z),u*np.exp(c*t),out))


def _response(experiments,gain):
    return np.array([evaluate(e,gain,typical=False) for e in experiments],dtype=float)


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
