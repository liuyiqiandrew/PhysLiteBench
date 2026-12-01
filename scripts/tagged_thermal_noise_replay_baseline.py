from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf,erfinv,roots_legendre

BOUNDS=(.69,1.31)


@lru_cache(maxsize=1)
def _grid():
    x,w=roots_legendre(25)
    x,w=(x+1)/2,w/2
    grid=np.meshgrid(x,x,x,x,indexing='ij',sparse=True)
    weight=w[:,None,None,None]*w[None,:,None,None]*w[None,None,:,None]*w[None,None,None,:]
    return grid,weight


def _current(R,setup):
    port=setup['port']
    impedances=[r+p for r,p in zip(R,setup['series'])]
    path=impedances[port]/sum(impedances)
    return [1-path if a==port else -path for a in range(3)]


def _score(e,R,w,arm):
    prep=e['preparation']
    data=[R[i]*v*j*j for i,(j,v) in enumerate(zip(_current(R,prep),prep['temperatures']))]
    chance=data[arm]/sum(data)
    flows=[]
    flux=[]
    for phase in e['settings']:
        mult=phase['tag_factor']
        values=R.copy()
        values[arm]=values[arm]+(mult-1)*w
        root=[j*np.sqrt(v) for j,v in zip(_current(values,phase),phase['temperatures'])]
        dev=np.sqrt(sum(x*x*y for x,y in zip(root,values)))
        flows.append([x/dev for x in root])
        flux.append(mult)
    terms=[a*b for a,b in zip(*flows)]
    tagged=terms[arm]*w*np.sqrt(flux[0]*flux[1])
    other=sum(a*r for a,r in zip(terms,R))-terms[arm]*w
    total={'tagged':tagged,'untagged':other,'all':other+tagged}[e['component']]
    return total*chance


def _one(e,gain,tracked=True):
    if e['observable']=='reference_resistance':
        return gain*e['drive']
    (x,y,u,v),W=_grid()
    a=np.pi*gain*np.asarray(e['scales'])/4
    lo,hi=[0.,1.] if e['tag_band'] is None else 2/np.pi*np.arcsin(np.sqrt(e['tag_band']))
    U=np.sin(.5*np.pi*(lo+(hi-lo)*x))**2
    other=(erfinv(u)**2,erfinv(v)**2)
    read=e['arm_read']
    arms=range(3) if read==-1 else [read]
    ans=0.
    for arm in arms:
        scale=a[arm]/(1-U) if tracked else a[arm]
        gate=e['total_band']
        zl,zh=(0.,np.inf) if gate is None else (scale/gate[1],scale/gate[0])
        if tracked:
            l,h=np.exp(-zh),np.exp(-zl)
            z=-np.log(np.maximum(np.finfo(float).tiny,l+(h-l)*y))
        else:
            l,h=erf(np.sqrt(zl)),erf(np.sqrt(zh))
            z=erfinv(l+(h-l)*y)**2
        spare=iter(other)
        R=[scale/z if i==arm else a[i]/next(spare) for i in range(3)]
        ans+=np.sum(W*(h-l)*_score(e,R,U*R[arm],arm))
    return float((hi-lo)*ans)


def _response(inputs,gain):
    return np.array([_one(e,gain,tracked=False) for e in inputs])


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
