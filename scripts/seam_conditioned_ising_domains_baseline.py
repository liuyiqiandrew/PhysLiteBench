from itertools import product
from math import factorial

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import beta as beta_function, betainc, roots_legendre

BOUNDS=(.69,1.31)
_x,_w=roots_legendre(25)
_x,_w=(_x+1)/2,_w/2


def cumulative(t,f,counts,total):
    a,b=counts
    n,m=total
    if a in (0,n):
        cut=(t-f*(a==n))/(1-f)
        if b in (0,m):
            return float(cut>=(b==m))
        return float(betainc(b,m-b,np.clip(cut,0.,1.)))
    if b in (0,m):
        cut=(t-(1-f)*(b==m))/f
        return float(betainc(a,n-a,np.clip(cut,0.,1.)))
    lo,hi=np.clip([(t-1+f)/f,t/f],0.,1.)
    result=betainc(a,n-a,lo)
    if lo<hi:
        x=lo+(hi-lo)*_x
        density=x**(a-1)*(1-x)**(n-a-1)/beta_function(a,n-a)
        result+=(hi-lo)*(_w@(density*betainc(b,m-b,np.clip((t-f*x)/(1-f),0.,1.))))
    return float(result)


def arc(length,f,probe,rate,count,tracked):
    all_states,observed=np.zeros((2,2,2)),np.zeros((2,2,2))
    for first in (0,1):
        for n in range(1,20):
            runs=(np.arange(n+1)+first)%2
            pos,neg=int(runs.sum()),int((runs==0).sum())
            base=rate**n*(length*f)**(pos-1)*(length*(1-f))**(neg-1)/(factorial(pos-1)*factorial(neg-1))
            last=int(runs[-1])
            all_states[first,last,0]+=base
            if count not in (-1,n):
                continue
            p=f
            if tracked:
                p=0.
                up,down=0,0
                for sign in runs:
                    if sign:
                        args=(pos,neg)
                        p+=cumulative(probe,f,(up,down),args)-cumulative(probe,f,(up+1,down),args)
                        up+=1
                    else:
                        down+=1
            observed[first,last]+=base*np.array([1-p,p])
    return all_states.sum(axis=-1),observed


def _one(e,gain,tracked=True):
    if e["observable"]=="reference_wall":
        return gain*e["drive"]
    lengths=[e["split"],1-e["split"]]
    rates=gain*np.array(e["rates"])
    q=np.exp(-gain*np.array(e["seam_energy"]))
    terms=[arc(*x,tracked) for x in zip(lengths,e["up_fractions"],e["probe_positions"],rates,e["wall_reads"])]
    D0,R0=terms[0]
    D1,R1=terms[1]
    keep=e["probe_signs"]
    keep_pairs=np.array([[keep[0] in (0,2*s-1) and keep[1] in (0,2*t-1) and
                          e["relation"] in ("any","equal" if s==t else "opposite") for t in range(2)] for s in range(2)])
    den,num=0.,0.
    for a,b,u,v in product(range(2),repeat=4):
        links=(int(b!=u),int(v!=a))
        weight=q[0]**links[0]*q[1]**links[1]
        den+=weight*D0[a,b]*D1[u,v]
        if all(text in (-1,value) for text,value in zip(e["seam_reads"],links)):
            num+=weight*(R0[a,b]@keep_pairs@R1[u,v])
    if e["normalization"]=="conditional":
        return num/den
    spread=float(rates@lengths)
    partition=np.prod(1+q)*np.exp(spread)+np.prod(1-q)*np.exp(-spread)
    return num/partition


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
