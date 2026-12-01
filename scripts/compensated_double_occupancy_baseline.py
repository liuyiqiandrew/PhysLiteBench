import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gamma,ndtr

BOUNDS=(.69,1.31)
x,w=leggauss(58)
Q,W=(x+1)/2,w/2


def _one(e,g,rectangle=False):
    f,l=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -(f+l)*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    h,k=c*e["hub_field"],c*e["pair_field"]
    a,b=f*h,l*k
    n0,n1=np.sqrt(f),np.sqrt(l)
    turn=np.exp((a*h+2*b*k)/2)/2
    if rectangle:
        B=turn*ndtr(a/n0)*ndtr(b/n1)**2
    else:
        xx=max(0.,a)+11*n0
        x=xx*Q
        y=-x[:,None]*Q
        steps=np.exp(-.5*((y-b)/n1)**2)/(np.sqrt(2*np.pi)*n1)
        part=ndtr(b/n1)*ndtr((x+b)/n1)
        part+=x*((steps*ndtr((x[:,None]+y+b)/n1))@W)
        density=np.exp(-.5*((x-a)/n0)**2)/(np.sqrt(2*np.pi)*n0)
        B=turn*xx*np.dot(W,density*part)
    F=f+4*l
    eta=np.sqrt((f+l)/F)
    slope=c*eta
    vm=f*(1-f/F)
    mu=slope*e["double_field"]*vm
    K=gamma(1-eta)*np.exp(mu*mu/(2*vm)-slope*e["offset"])/(np.sqrt(2*np.pi*F)*slope)
    ratio=K/B**eta
    p=quad(lambda t:-np.expm1(-ratio*t**eta)*np.exp(-t),0,np.inf,epsabs=2e-11)[0]
    if e["observable"]=="split_fraction":
        return 1-p
    if e["bridge_band"] is not None:
        low,high=e["bridge_band"]
        p*=ndtr((high-mu)/np.sqrt(vm))-ndtr((low-mu)/np.sqrt(vm))
    return p*(1-eta) if e["observable"]=="double_echo" else p


def _response(inputs,gain):
    return np.array([_one(e,gain,rectangle=True) for e in inputs],dtype=float)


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
