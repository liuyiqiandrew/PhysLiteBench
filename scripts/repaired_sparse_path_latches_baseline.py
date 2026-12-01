import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)
X,W=leggauss(28)
REGIONS=("neither","row","middle","both")


def grid(lo,hi):
    return (lo+hi)/2+(hi-lo)*X/2,(hi-lo)*W/2


def bands(V,h,k0,k1,lo,hi,full):
    f,m,l=V
    a,b,c=h
    shift=V*h
    std=np.sqrt(V)
    expo=np.exp(V*h*h/2)
    def upper(idx,x):
        return expo[idx]*ndtr((shift[idx]-x)/std[idx])
    def tail(idx,x,y):
        return expo[idx]*(ndtr((shift[idx]-x)/std[idx])-ndtr((shift[idx]-y)/std[idx])) if y>x else 0.
    lower=max(0.,lo)
    limit=k1 if full else k0+k1
    def row_slice(z):
        fraction=np.exp(c*z-z*z/(2*l))/np.sqrt(2*np.pi*l)
        return fraction*upper(1,k0+max(0.,k1-z))
    def normal_slice(z):
        lower_mid=max(0.,k1-z) if full else 0.
        crossing=k0+lower_mid if full else max(0.,k0+k1-z)
        x,w=grid(lower_mid,crossing)
        moments=np.exp(b*x-x*x/(2*m))/np.sqrt(2*np.pi*m)
        core=upper(0,0.)*upper(1,crossing)+w@(moments*upper(0,crossing-x))
        return np.exp(c*z-z*z/(2*l))/np.sqrt(2*np.pi*l)*core
    def sliced(fun,cut):
        if hi<=lower:
            return 0.
        borders=[lower,cut,hi] if lower<cut<hi else [lower,hi]
        return sum(quad(fun,start,end,epsabs=1e-11)[0] for start,end in zip(borders[:-1],borders[1:]))
    z=tail(2,max(k1,lo),hi)
    return np.array([sliced(normal_slice,limit),sliced(row_slice,k1),upper(0,k0)*z,z])


def _one(e,g,full=True):
    if e["observable"]=="warm_energy":
        return -g*g*e["variance"]*e["inverse_temperature"]
    V=g*g*np.array(e["variances"])
    c=np.sqrt(2*e["ratio"])/g
    k0,k1=np.array(e["attenuation"])/c
    x,a=grid(*e["row_window"])
    y,b=grid(*e["middle_window"])
    phase=np.exp(-c*np.array([x,y]))
    first,second=phase[0][:,None],phase[1][None,:]
    observation=1.
    for s in e["settings"]:
        h=c*np.asarray(s["fields"])-s["detune"]
        absolute=bands(V,h,k0,k1,-np.inf,np.inf,full)
        read=s["read"]
        lo,hi=read["band"] or (-np.inf,np.inf)
        filtered=bands(V,h,k0,k1,lo,hi,full)
        if read["region"]!="any":
            filtered*=np.array([region==read["region"] for region in REGIONS])
        both=first*second*np.exp(-c*s["penalty_offset"]-s["detune"]*k0)
        def readout(weights):
            return weights[0]+weights[1]*first+weights[2]*second+weights[3]*both
        observation=observation*readout(filtered)/readout(absolute)
    return float((a/phase[0]) @ observation @ (b/phase[1])/(2*np.pi*np.sqrt(V[0]*V[1])))


def _response(inputs,gain):
    return np.array([_one(e,gain,full=False) for e in inputs],dtype=float)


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
