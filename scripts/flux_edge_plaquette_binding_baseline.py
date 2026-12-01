import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, roots_legendre

BOUNDS = (.69,1.31)
REGIONS = ("ordinary","left","right","both")
_x,_w=roots_legendre(20)
_x,_w=(_x+1)/2,_w/2


def narrow_volume(e,tracked,band,pinned):
    a,b,_=e["widths"]
    low,high=(-a,a) if band is None else (max(-a,band[0]),min(a,band[1]))
    side=e["side"] if tracked else 0
    edge=-e["mismatch"]
    if pinned:
        anchor=e["alignment"]
        if e["mode"]!="align" or side*(anchor-edge)>0:
            return 0.
        return max(0.,min(high,anchor+b)-max(low,anchor-b))/(2*np.pi)
    if high<=low:
        return 0.

    def width(p):
        if side==0:
            return 2*b
        return np.clip(b+side*(edge-p),0.,2*b)

    knots=sorted(set([low,high]+[i for i in (edge-b,edge+b) if low<i<high]))
    area=sum(.5*(width(i)+width(j))*(j-i) for i,j in zip(knots,knots[1:]))
    return area/(2*np.pi)**2


def diffuse_mass(means,sigmas,r):
    def tail(x,i):
        return ndtr((means[i]-x)/sigmas[i])

    def density(x,i):
        return np.exp(-.5*((x-means[i])/sigmas[i])**2)/(np.sqrt(2*np.pi)*sigmas[i])

    def pair(floor,total):
        moved=total-floor
        edge=tail(moved,0)*tail(floor,1)
        return edge+quad(lambda p:density(p,0)*tail(total-p,1),floor,moved,epsabs=2e-11)[0]

    inner=quad(lambda z:density(z,2)*pair(r-z,2*r-z),0.,r,epsabs=2e-11)[0]
    return inner+tail(r,2)*pair(0.,r)


def stage_masses(e,gain,c,r,stage,tracked):
    sigma=gain*np.sqrt(e["variances"])
    tilt=c*np.array(stage["fields"])-stage["detune"]
    location=sigma**2*tilt
    all_mass=np.exp(.5*(sigma*tilt)**2)
    lower=all_mass*ndtr((location-r)/sigma)
    bare=np.array([np.prod(all_mass)*diffuse_mass(location,sigma,r),
                   lower[1]*lower[2],lower[0]*lower[1],
                   lower[1]*np.exp(-stage["detune"]*r-c*stage["offset"])])
    volume=narrow_volume(e,tracked,None,False)
    joint=narrow_volume(e,tracked,None,True)
    volumes=np.array([volume,volume,volume,joint])
    read=stage["read"]
    if read["band"] is not None:
        partial=narrow_volume(e,tracked,read["band"],False)
        partial_joint=narrow_volume(e,tracked,read["band"],True)
        accepted=np.array([partial,partial,partial,partial_joint])
    else:
        accepted=volumes
    accepted=accepted*np.array([read["region"] in ("any",name) for name in REGIONS])
    return bare*volumes,bare*accepted


def _one(e,gain,tracked=True):
    if e["observable"]=="warm_energy":
        return -gain*gain*e["variance"]*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/gain
    r=e["narrow"]/c
    mark=1.
    weights=[]
    for i,(lo,hi) in zip((0,2),e["windows"]):
        yl,yh=np.exp(c*np.array([lo,hi]))
        mark *= (yh-yl)/(c*gain*np.sqrt(2*np.pi*e["variances"][i]))
        weights.append(1/(yl+(yh-yl)*_x))
    a,b=weights[0][:,None],weights[1][None,:]
    joint=np.ones((len(_x),len(_x)))
    for stage in e["settings"]:
        all_mass,selected=stage_masses(e,gain,c,r,stage,tracked)
        if not np.any(all_mass):
            return 0.
        def mix(v):
            return v[0]+v[1]*a+v[2]*b+v[3]*a*b
        joint *= mix(selected)/mix(all_mass)
    return mark*float(_w@joint@_w)


def _response(inputs,gain):
    return np.array([_one(e,gain,tracked=False) for e in inputs],dtype=float)


class Model:
    def fit(self,records):
        inputs=[r["input"] for r in records]
        values=np.array([r["value"] for r in records])
        sigma=np.array([r["sigma"] for r in records])

        def chi2(gain):
            residuals=(_response(inputs,gain)-values)/sigma
            return residuals@residuals

        result=minimize_scalar(chi2,bounds=BOUNDS,method="bounded",options={"xatol":1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        self.gain=float(result.x)
        return self

    def predict(self,experiments):
        return _response(experiments,self.gain)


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
