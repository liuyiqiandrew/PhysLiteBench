import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS = (.69,1.31)
X,W = leggauss(18)
Q,V = leggauss(50)


def grid(a,b,deep=False):
    x,w = (Q,V) if deep else (X,W)
    return (a+b)/2+(b-a)*x/2,(b-a)*w/2


def density(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def patch(windows,delta,rho,v,c,correct):
    (a,b),(l,r) = windows
    d,e = delta
    if rho==1.:
        left,right = max(a,l),min(b,r)
        if d>0 or e<0 or left>=right:
            return np.zeros((3,0))
        x,w = grid(left,right)
        return np.array([x,x,w*density(0.,v)*np.exp(c*x)])
    cuts = sorted({a,b,*[q for q in [l-d,l-e,r-d,r-e] if a<q<b]})
    scale = density(0.,v)**2/np.sqrt(1-rho*rho)
    exponent = c/(1+rho) if correct else c
    rows = []
    for m,n in zip(cuts[:-1],cuts[1:]):
        x,wx = grid(m,n)
        lo,hi = np.maximum(l,x+d),np.minimum(r,x+e)
        width = np.maximum(0.,hi-lo)
        y = lo[:,None]+width[:,None]*(1+X)/2
        x = np.broadcast_to(x[:,None],y.shape)
        weight = wx[:,None]*width[:,None]*W/2*scale*np.exp(exponent*(x+y))
        rows.append(np.array([x.ravel(),y.ravel(),weight.ravel()]))
    return np.concatenate(rows,axis=1)


def cloud(vf,vl,h,band=None,local=False):
    a,b = (-np.inf,np.inf) if band is None else band
    lf,ll = h
    mf,ml = vf*lf,vl*ll
    sf,sl = np.sqrt([vf,vl])
    leaf_tilt = np.exp(ll*ml/2)
    if local:
        a = max(0.,a)
        return leaf_tilt*(ndtr((b-ml)/sl)-ndtr((a-ml)/sl)) if a<b else 0.
    a,b = max(a,ml-11.5*sl),min(b,ml+11.5*sl)
    if a>=b:
        return 0.
    cuts = [a,0.,b] if a<0.<b else [a,b]
    parts = []
    for left,right in zip(cuts[:-1],cuts[1:]):
        y,w = grid(left,right,deep=True)
        parts.append(w@(density(y-ml,vl)*ndtr((mf-np.maximum(0.,-y))/sf)))
    return np.exp(lf*mf/2)*leaf_tilt*sum(parts)


def answer(e,g,correct=True):
    vf,vl = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*(vf+vl)
    c = np.sqrt(2*e["ratio"])/g
    roots,r0,rw = patch(e["root_windows"],e["root_difference"],e["correlations"][0],vf,c,correct)
    sites,s0,sw = patch(e["site_windows"],e["site_difference"],e["correlations"][1],vl,c,correct)
    product = 1.
    for j,(z,t,s) in enumerate(zip([roots,r0],[sites,s0],e["settings"])):
        h = c*np.asarray(s["fields"])-s["window"]
        atom = np.exp(-c*z)[:,None]
        site = atom*np.exp(-c*t)
        denom = cloud(vf,vl,h)+atom*cloud(vf,vl,h,local=True)+site
        product = product*site/denom
        other = e["other"]
        if other is not None and other["setting"]==j:
            local = other["region"]=="local"
            read = cloud(vf,vl,h,other["band"],local)
            product = product*read*(atom if local else 1.)/denom
    return float(rw@(product@sw))


def _response(experiments,gain):
    return np.array([answer(e,gain,correct=False) for e in experiments],dtype=float)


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
