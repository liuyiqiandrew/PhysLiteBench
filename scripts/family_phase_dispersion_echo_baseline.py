import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

BOUNDS=(.69,1.31)


def bound(b):
    return (-np.inf,np.inf) if b is None else b


def area(a,b):
    a,b=min(a,b),max(a,b)
    z=(b-a)/a
    return 1/a if abs(z)<1e-12 else np.log1p(z)/(a*z)


def _one(e,g,unresolved=False):
    F,L=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -(F+L)*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    sf,sl=np.sqrt(F),np.sqrt(L)
    h=np.array([c*np.array(s["fields"])-s["detune"] for s in e["settings"]])
    blades=np.array([s["slopes"] for s in e["settings"]])
    phase=e["settings"][0]["phase"]-e["settings"][1]["phase"]
    yr=[bound(s["leaf_band"]) for s in e["settings"]]
    xr=[bound(s["root_band"]) for s in e["settings"]]

    def bmass(R):
        t=L*R[1]
        f=lambda x:np.exp(-x*x/(2*F)+R[0]*x)*ndtr((x+t)/sl)
        return np.exp(.5*t*R[1])*quad(f,0,np.inf,epsabs=1e-12)[0]/(np.sqrt(2*np.pi)*sf)

    B=np.array([bmass(v) for v in h])
    base=h[:,1]
    l=np.exp(.5*L*base**2)*ndtr(sl*base)
    s0,s1=e["settings"]
    pair=s0["family_amplitude"]*s1["family_amplitude"]
    same=pair+s0["site_amplitude"]*s1["site_amplitude"]
    total=0j
    xlo=max(x[0] for x in xr)
    xhi=min(x[1] for x in xr)
    if pair and xlo<=0<=xhi:
        forsign=[xlo<=0<xhi,xlo<0<=xhi]
        t=B/l
        outside=area(t[0]+1,t[1]+1)
        signmass=(area(*t)-outside)*forsign[0]+outside*forsign[1]
        q=1+0j
        for j,(a,b) in enumerate(yr):
            a=max(a,0.)
            if b<=a:
                q=0j
                break
            v=base[j]+(1j if j==0 else -1j)*blades[j,1]
            upper=ndtr((b-L*v)/sl) if np.isfinite(b) else 1.
            m=np.exp(.5*L*v*v)*(upper-ndtr((a-L*v)/sl))
            q*=m/l[j]
        total+=pair*q*signmass/(c*sf*np.sqrt(2*np.pi))

    lo=max(0.,xlo,-yr[0][1],-yr[1][1])
    hi=min(xhi,-yr[0][0],-yr[1][0])
    if same and hi>lo and not unresolved:
        D=h[:,0]-h[:,1]
        det=blades[0,0]-blades[0,1]-blades[1,0]+blades[1,1]
        var=(1/F+1/L)**-1
        end=max(lo,min(hi,max(0.,D.max())*var+12*np.sqrt(var)))
        def f(x):
            a=B*np.exp(-D*x)
            return np.exp(-x*x*(1/F+1/L)/2)*area(*a)*np.exp(1j*det*x)
        total+=same/(2*np.pi*sf*sl*c)*(quad(lambda x:f(x).real,lo,end,epsabs=1e-12)[0]
                                     +1j*quad(lambda x:f(x).imag,lo,end,epsabs=1e-12)[0])
    ans=total*np.exp(1j*phase)
    return ans.real if e["observable"]=="echo_real" else ans.imag


def _response(inputs,gain):
    return np.array([_one(e,gain,unresolved=True) for e in inputs],dtype=float)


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
