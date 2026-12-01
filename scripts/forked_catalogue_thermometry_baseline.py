import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS = (.69, 1.31)
x,w = leggauss(56)
U,W = (x+1)/2,w/2
x,w = leggauss(27)
U_TAG,W_TAG = (x+1)/2,w/2


def _bulk(v,r,shortcut):
    mu = v*r
    h = np.sqrt(v)
    factor = np.exp(np.dot(mu,r)/2)
    half = ndtr(mu/h)
    if shortcut:
        return factor*np.prod(half)
    xmax = max(0.,mu[0])+11*h[0]
    x = xmax*U
    p = np.exp(-.5*((x-mu[0])/h[0])**2)/(np.sqrt(2*np.pi)*h[0])
    b = half[1]*ndtr((mu[2]+x)/h[2])
    y = -x[:,None]*U
    q = np.exp(-.5*((y-mu[1])/h[1])**2)/(np.sqrt(2*np.pi)*h[1])
    cond = ndtr((x[:,None]+y+mu[2])/h[2])
    b += np.sum(q*cond*W,axis=1)*x
    return factor*xmax*np.dot(W,p*b)


def _one(e,g,shortcut=False):
    v=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -v.sum()*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    tag=[]
    q=[]
    for a,b in e["windows"]:
        l,h = np.exp(c*np.array([a,b]))
        tag.append(1/(l+(h-l)*U_TAG))
        q.append((h-l)*W_TAG/c)
    root,left,right=tag[0][:,None,None],tag[1][None,:,None],tag[2][None,None,:]
    values=np.prod((2*np.pi*v)**(-.5))
    for s in e["settings"]:
        r=c*np.array(s["fields"])-s["detune"]
        remote=_bulk(v,r,shortcut)
        ll,rr=(np.exp(.5*v*r*r)*ndtr(np.sqrt(v)*r))[1:]
        local=root*(ll+left)*(rr+right)
        total=local+remote
        numerator={"remote":remote,"local":local,"pair":root*left*right,
                   "left":root*left*rr,"right":root*ll*right,"untagged":root*ll*rr,"any":total}[s["read"]]
        values=values*numerator/total
    return np.sum(values*q[0][:,None,None]*q[1][None,:,None]*q[2][None,None,:])


def _response(inputs,gain):
    return np.array([_one(e,gain,shortcut=True) for e in inputs],dtype=float)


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
