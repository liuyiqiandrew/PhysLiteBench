from math import inf, pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfcx, roots_legendre

BOUNDS=(.69,1.31)


def _grid(n,edges):
    x,w=roots_legendre(n)
    cuts=np.array(sorted(set(edges)))
    h=np.diff(cuts)[:,None]/2
    return (((cuts[:-1,None]+cuts[1:,None])/2+h*x).ravel(),(h*w).ravel())


_EDGES=[0.,.019,.047,.09,.156,.254,.39,.57,.82,1.12,1.52,2.03,2.79,3.93,5.8,8.]
_Z,_ZW=_grid(10,_EDGES)
_HN=_ZW*2*np.exp(-_Z**2)/sqrt(pi)
_R,_RW=roots_legendre(36)
_R,_RW=(_R+1)/2,_RW/2


def _bank(scale,band):
    lo,hi=band or (0.,inf)
    c=scale*sqrt(pi)
    a=c/(2*sqrt(hi))
    b=min(8.,c/(2*sqrt(lo))) if lo else 8.
    t,w=_grid(11,[a,b]+[i for i in _EDGES if a<i<b])
    return t,w*2*np.exp(-t*t)/sqrt(pi),(c/(2*t))**2


def _stick(t):
    z=_Z[None,:]
    total=np.sqrt(t[:,None]**2+z*z)
    share=(z/total)**2
    leftover=(t[:,None]/total)**2
    H2=1-sqrt(pi)*t*erfcx(t)
    H3=share**2 @ _HN
    H4=share**3 @ _HN
    K=(share*leftover**2*(1-sqrt(pi)*total*erfcx(total))) @ _HN
    return H2,H3,H4,K


def _gate(e,a,b):
    mass=(a+b)
    V=a*b/mass
    d=e['coupling']
    width=e['width']
    r=e['rate']
    if r<1:
        z=2*width/(pi*d*np.sqrt(a*b))
        return z,0.,0.
    if r>1:
        z=2*min(1.,width)/np.sqrt(2*pi*mass)
        return z,z*V,3*z*V**2
    q=np.sqrt(V)
    edge=np.minimum(14.,abs(1-width)/(d*q))
    top=np.minimum(14.,(1+width)/(d*q))
    vals=np.zeros((3,)+V.shape)
    for i,(lo,hi) in enumerate(((0.,edge),(edge,top))):
        t=lo if np.ndim(lo)==0 else lo[...,None]
        u=hi if np.ndim(hi)==0 else hi[...,None]
        x=t+_R*(u-t)
        Z=x*q[...,None]
        L=2*min(1.,width) if i==0 else np.maximum(0.,1+width-d*Z)
        mu=(u-t)*np.exp(-x*x/2)*L*_RW
        vals+=np.array([mu.sum(axis=-1),(mu*Z*Z).sum(axis=-1),(mu*Z**4).sum(axis=-1)])
    return vals/(pi*np.sqrt(mass))


def _integral(e,g,bands,draw,conditioned):
    a,b=g*np.asarray(e['scales'])
    ta,wa,A=_bank(a,bands[0])
    tb,wb,B=_bank(b,bands[1])
    s,t=A[:,None],B[None,:]
    F,M,N=_gate(e,s,t)
    if not draw:
        return float(wa @ F @ wb)
    H2,H3,H4,K=_stick(ta)
    J2,J3,J4,L=_stick(tb)
    H2,H3,H4,K=(v[:,None] for v in (H2,H3,H4,K))
    J2,J3,J4,L=(v[None,:] for v in (J2,J3,J4,L))
    if conditioned:
        G0,G1=M/s-F,M/t-F
        D0,D1=N/s**2-6*M/s+3*F,N/t**2-6*M/t+3*F
        X=N/(s*t)-M*(1/s+1/t)+F
    else:
        G0=G1=D0=D1=X=0.
    pair0=3*F*H2+6*G0*H3+D0*H4
    pair1=3*F*J2+6*G1*J3+D1*J4
    cross=F+G0*H2+G1*J2+X*H2*J2
    dist0=F*(1-H2)+2*G0*(H2-H3)+D0*K
    dist1=F*(1-J2)+2*G1*(J2-J3)+D1*L
    read=[]
    for cfg in e['settings']:
        rates=np.stack(np.broadcast_arrays(s*cfg['multipliers'][0],t*cfg['multipliers'][1]),axis=-1)
        value=rates/rates.sum(axis=-1,keepdims=True)
        read.append(value*((np.arange(2)==cfg['read'])|(cfg['read']==-1)))
    x,y=read
    same=x[...,0]*y[...,0]*pair0+x[...,1]*y[...,1]*pair1
    diff=x[...,0]*y[...,0]*dist0+x[...,1]*y[...,1]*dist1+(x[...,0]*y[...,1]+x[...,1]*y[...,0])*cross
    return float(wa @ dict(same=same,different=diff,any=same+diff)[e['relation']] @ wb)


def _one(e,gain,conditioned=True):
    if e['observable']=='reference_noise':
        return gain*e['drive']
    score=_integral(e,gain,e['total_bands'],True,conditioned)
    return score/_integral(e,gain,(None,None),False,conditioned) if e['normalization']=='conditional' else score


def _response(inputs,gain):
    return np.array([_one(e,gain,conditioned=False) for e in inputs])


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
