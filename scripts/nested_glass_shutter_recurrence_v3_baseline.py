from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaincinv, betaln, gammaincinv, gammaln, softmax
from scipy.stats import qmc

BOUNDS=(.69,1.31)
NAMES=("tag","sibling","cousin","remote")


@lru_cache(None)
def _nodes():
    return qmc.Sobol(4,scramble=True,seed=89073118).random_base2(18)


def _log_weight(a,b,u):
    x=betaincinv(a,b,u)
    floor=1e-240
    asymptotic=(np.log(u)+np.log(a)+betaln(a,b))/a
    return np.where(x<floor,asymptotic,np.log(np.maximum(floor,x)))


@lru_cache(maxsize=6)
def _log_masses(a,b,c,tracked):
    U=_nodes()
    if tracked:
        α=np.array([1-c,c-b,b-a,a])
        X=gammaincinv(α,U)
        floor=1e-240
        log_tail=(np.log(U)+gammaln(1+α))/α
        return np.where(X<floor,log_tail,np.log(np.maximum(X,floor)))
    A=np.array([1-a,1-b,1-c])
    B=np.array([a,b,c])
    pick=_log_weight(A,B,U[:,:3])
    leave=_log_weight(B,A,1-U[:,:3])
    return np.column_stack([pick.sum(axis=1),pick[:,:2].sum(axis=1)+leave[:,2],
                            pick[:,0]+leave[:,1],leave[:,0]])


def relation_table(e,a,b,c,tracked):
    family=np.ones((4,4))
    family[-1,:]=family[:,-1]=0.
    family[-1,-1]=(1-a)/(1+a)
    middle=np.zeros((4,4))
    middle[:2,:2]=1.
    middle[2,2]=(1-b)/(1+b-a) if tracked else (1-b)/(1+b)
    middle[3,3]=(1-b)/(1+a) if tracked else (1-b)*family[-1,-1]
    recurrent=[1.,(1-c)/(1+c-b),(1-c)/(1+b-a),(1-c)/(1+a)] if tracked else [1.,(1-c)/(1+c),
              (1-c)*middle[2,2],(1-c)*middle[3,3]]
    return {"family":family,"branch":middle,"site":np.diag(recurrent),"different_families":1-family,
            "different_branches":1-middle,"any":np.ones((4,4))}[e["relation"]]


def _one(e,gain,tracked=False):
    if e["observable"]=="warm_energy":
        return -gain*gain*sum(e["variances"])*e["beta"]
    a,b,c=np.sqrt(2*np.asarray(e["ratios"]))/(gain*e["beta"])
    log_mass=_log_masses(a,b,c,tracked)
    probes=[softmax(log_mass,axis=1)]
    selected=[]
    for phase in e["settings"]:
        bias=np.r_[np.cumsum(phase["shifts"])[::-1],0.]
        weights=np.where(phase["open"],e["beta"]*bias,-np.inf)
        shares=softmax(log_mass+weights,axis=1)
        probes.append(shares)
        selected.append(shares*[phase["read"] in (r,"any") for r in NAMES])
    read=relation_table(e,a,b,c,tracked)
    result=np.einsum("...i,ij,...j->...",selected[0],read,selected[1])
    for probe in e["probes"]:
        size={"family":3,"branch":2,"site":1}[probe["scope"]]
        mass=probes[probe["phase"]+1][...,:size].sum(axis=-1)
        result*=np.exp(-.5*((mass-probe["center"])/probe["width"])**2)
    return float(np.mean(result))


def _response(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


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
