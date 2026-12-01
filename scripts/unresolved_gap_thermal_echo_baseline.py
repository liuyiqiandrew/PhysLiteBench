import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)
x,w=leggauss(62)
U,W=(x+1)/2,w/2


def _one(e,g,closed=False):
    F,L=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -(F+L)*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    l,h=np.exp(c*np.array(e["family_window"]))
    A=1/(l+(h-l)*U)
    dmeasure=W*(h-l)/(c*np.sqrt(2*np.pi*F))
    D=[]
    tilts=[]
    for fld,det in zip(e["fields"],e["detunes"]):
        tx,ty=c*np.array(fld)-det
        tilts.append(ty)
        far=max(0.,F*tx)+10*np.sqrt(F)
        x=far*U
        density=np.exp(-x*x/(2*F)+tx*x)/np.sqrt(2*np.pi*F)
        remote=far*np.dot(W,density*ndtr((x+L*ty)/np.sqrt(L)))*np.exp(L*ty**2/2)
        local=np.exp(L*ty**2/2)*ndtr(np.sqrt(L)*ty)
        D.append(remote+A*local)
    g0,g1=e["gap_window"]
    ylo,yhi=max(0.,e["y_windows"][0][0],e["y_windows"][1][0]),min(e["y_windows"][0][1],e["y_windows"][1][1])
    result=0.
    if e["relation"]!="same" and yhi>ylo:
        y=ylo+(yhi-ylo)*U
        density=np.exp(-y*y/L+sum(tilts)*y)/(2*np.pi*L)
        result+=(g1-g0)*(yhi-ylo)*np.dot(W,density)*np.dot(dmeasure,A*A/(D[0]*D[1]))
    if e["relation"]!="different" and g0<=0<=g1:
        for sign in [1,-1]:
            if closed:
                ok=all(a<=0<=b for a,b in e["y_windows"])
            elif sign==1:
                ok=all(a<=0<b for a,b in e["y_windows"])
            else:
                ok=all(a<0<=b for a,b in e["y_windows"])
            if not ok:
                continue
            v=(U+(sign<0))/2
            dx=[q[:,None]*(1-v)+A[:,None]*v for q in D]
            part=.5*np.dot(1/(dx[0]*dx[1]),W)*A*A/(c*np.sqrt(2*np.pi*L))
            result+=np.dot(dmeasure,part)
    return result


def _response(inputs,gain):
    return np.array([_one(e,gain,closed=True) for e in inputs],dtype=float)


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
