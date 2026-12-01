import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)
A,AW=leggauss(18)
B,BW=leggauss(21)
Q,W=(1+A)/2,AW/2


def band(s):
    return (-np.inf,np.inf) if s["read"]["band"] is None else s["read"]["band"]


def _one(e,g,independent_sites=False):
    F,L=g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -(F+L)*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    lo,hi=e["line_window"]
    exp0=np.exp(c*lo)
    span=exp0*np.expm1(c*(hi-lo))
    exact=span/c
    intensity=exact/np.sqrt(2*np.pi*L)
    pair_same=intensity/(2*c*np.sqrt(2*np.pi*F))
    pair_different=(exact**2)/(16*np.pi*(F+L))
    related=e["type"]
    width=np.sqrt(F*L/(F+L))
    flags=[]
    for s in e["settings"]:
        H=c*np.asarray(s["fields"])-s["detune"]
        tilt=H[1]
        center=tilt*L
        spr=np.sqrt(L)
        full=np.exp(tilt*tilt*L/2)*ndtr(center/spr)
        a,b=band(s)
        read=s["read"]["region"]
        wanted=max(0.,a)
        response=0.
        if read in ("siblings","any") and b>wanted:
            response=np.exp(tilt*tilt*L/2)*(ndtr((b-center)/spr)-ndtr((wanted-center)/spr))
        gates=(read in ("lower","any"),read in ("higher","any"))
        flags.append((H[0]-H[1],full,response,gates,a,b,
                      np.exp(c*np.array(s["boosts"]))))
    out=0.
    if related!="different" and not independent_sites:
        cut=np.array([0.,.015,.07,.28,1.,3.,8.,20.,39.])
        u0=((cut[1:,None]+cut[:-1,None])/2+(cut[1:,None]-cut[:-1,None])*B/2).ravel()
        w0=((cut[1:,None]-cut[:-1,None])*BW/2).ravel()*np.exp(-u0)
        family=u0
        p=np.log(exp0+span*Q)/c
        q=np.log(exp0+span*(Q[:,None]+(1-Q)[:,None]*Q))/c
        result=1.
        for phase,full,read,gates,a,b,boost in flags:
            T0=np.exp(-c*p)[:,None,None]*boost[0]*intensity
            T1=np.exp(-c*q)[...,None]*boost[1]*intensity
            gate=a<=0<b
            result=result*(gate*(gates[0]*T0+gates[1]*T1)+family*read)/(T0+T1+family*full)
        z=np.einsum("ijk,i,j,k->",result,2*(1-Q)*W,W,w0)
        out+=pair_same*z

    if related!="same" and all(any(x[3]) for x in flags):
        right=9*width
        x_edges={0.,right}
        for *_,a,b,boost in flags:
            x_edges.update(v for v in (-a,-b) if 0<v<right)
        edges=sorted(x_edges)
        xx=np.concatenate([(f+h)/2+(h-f)*A/2 for f,h in zip(edges[:-1],edges[1:])])
        weights=np.concatenate([(h-f)*AW/2 for f,h in zip(edges[:-1],edges[1:])])
        weights*=2*np.exp(-.5*(xx/width)**2)/(np.sqrt(2*np.pi)*width)
        average=0.
        for u,wu in zip(Q,W):
            p=np.log(exp0+span*u)/c
            q=np.log(exp0+span*(u+(1-u)*Q))/c
            result=1.
            for phase,full,read,gates,a,b,boost in flags:
                allowed=(a<=-xx)&(-xx<=b)
                T0=(np.exp(-c*p+phase*xx)*boost[0])[None,:,None]
                T1=np.exp(-c*q[:,None,None]+phase*xx)*boost[1]
                result=result*(gates[0]*allowed[None,:,None]*T0+gates[1]*allowed*T1)/(T0+T1)
            average+=wu*2*(1-u)*np.einsum("ijk,i,j,k->",result,W,weights,weights)
        out+=pair_different*average
    return float(out)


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
