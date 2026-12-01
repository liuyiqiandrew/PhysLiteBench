from itertools import product
from math import factorial

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre

BOUNDS=(.69,1.31)
_x,_w=roots_legendre(43)
_x,_w=(_x+1)/2,_w/2
SIGNS=list(product((0,1),repeat=2))


def ring(e,g,filtered):
    chance=np.exp(-g*np.array(e["seam_energy"]))
    result=np.zeros((4,4))
    for i,(a,b) in enumerate(SIGNS):
        for j,(c,d) in enumerate(SIGNS):
            flags=int(b!=c),int(d!=a)
            if filtered and not all(v in (-1,k) for v,k in zip(e["seam_reads"],flags)):
                continue
            result[i,j]=chance[0]**flags[0]*chance[1]**flags[1]
    return result


def pattern(length,size,rate,count):
    size=np.asarray(size)
    arr=np.zeros((4,*size.shape))
    for i,(first,last) in enumerate(SIGNS):
        for n in range(1,22):
            if count not in (-1,n) or (first+n)%2!=last:
                continue
            p=(n+1+first)//2-1
            q=n-1-p
            arr[i]+=rate**n*size**p*(length-size)**q/(factorial(p)*factorial(q))
    return arr


def record(e,gains,filtered,tracked):
    x=e["split_code"]
    units=(x,10-x)
    sizes=tuple(k/10 for k in units)
    anchor=units[e["anchor"]]
    offset=e["offset"]
    gate=e["wall_reads"] if filtered else [-1,-1]
    fit=ring(e,gains,filtered)
    edges=np.eye(4)[[0,3]]
    r=gains*np.array(e["rates"])
    probe=e["probe"] if filtered else None

    def flux(a,b):
        pair=(a,b)
        if probe is None:
            return np.ones_like(a+b)
        idx=probe["arc"]
        x=pair[idx]/sizes[idx]
        return np.exp(-.5*((x-probe["center"])/probe["width"])**2)

    if offset==0:
        val=0.
        for j in (0,1):
            if units[j]!=anchor or any(k not in (-1,0) for k in gate):
                continue
            marks=(1-j,j)
            cells=(marks[0]*sizes[0],marks[1]*sizes[1])
            val+=(edges[marks[0]] @ fit @ edges[marks[1]])*flux(*cells)
        return val
    c=anchor/10
    l,h=max(0.,c-sizes[1]),min(sizes[0],c)
    q=l+(h-l)*_x
    left,right=[pattern(sizes[i],p,r[i],gate[i]) for i,p in enumerate((q,c-q))]
    val=(h-l)*(_w@(np.einsum("ik,ij,jk->k",left,fit,right)*flux(q,c-q)))
    if tracked:
        for j in (0,1):
            if gate[j] not in (-1,0):
                continue
            k=1-j
            for pure in (0,1):
                u=anchor-pure*units[j]
                if u<0 or u>units[k] or (u==0 and offset<0) or (u==units[k] and offset>0):
                    continue
                tables=[None,None]
                tables[j]=edges[pure]
                tables[k]=pattern(sizes[k],u/10,r[k],gate[k])
                occupy=(pure*sizes[j],u/10) if j==0 else (u/10,pure*sizes[j])
                val+=(tables[0]@fit@tables[1])*flux(*occupy)
    return val


def _one(e,gain,tracked=True):
    if e["observable"]=="reference_wall":
        return gain*e["drive"]
    return float(record(e,gain,True,tracked)/record(e,gain,False,tracked))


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
