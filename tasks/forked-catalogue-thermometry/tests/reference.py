from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import qmc

PARAMETER = "gain"
TRUE_PARAMETER = 1.076
CALIBRATION_SEED = 28314881
NOISE_FRACTION = .0037
Q = qmc.Sobol(3,scramble=True,seed=65036).random_base2(17).T


def scalar_density(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


@lru_cache(maxsize=128)
def remote(G,tilts):
    V = G[1]+G[2]
    R = G[1]/V
    m = np.array(G)*tilts
    J = np.exp(np.dot(tilts,m)/2)
    sd = np.sqrt(R*G[2])
    def stack(x):
        def under(s):
            loc = m[1]+R*(s-m[1]-m[2])
            part = ndtr((s+x-loc)/sd)-ndtr((-x-loc)/sd)
            return scalar_density(s-m[1]-m[2],V)*part
        return scalar_density(x-m[0],G[0])*quad(under,-x,np.inf,epsabs=2e-10)[0]
    return J*quad(stack,0,np.inf,epsabs=3e-9)[0]


def evaluate(e,g):
    variances=list(g*g*np.array(e["variances"]))
    if e["observable"]=="warm_energy":
        return -sum(variances)*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    lo,hi = np.array(e["windows"]).T
    d = lo[:,None]+(hi-lo)[:,None]*Q
    weights = np.exp(c*d)
    prob = weights.prod(axis=0)*np.prod(hi-lo)*np.prod(scalar_density(0,np.array(variances)))
    tags = 1/weights
    for s in e["settings"]:
        slopes=c*np.array(s["fields"])-s["detune"]
        far=remote(tuple(variances),tuple(slopes))
        U,V=[quad(lambda y:scalar_density(0,variances[j])*np.exp(-y*y/(2*variances[j])+slopes[j]*y),0,np.inf)[0] for j in [1,2]]
        T,L,R=tags
        cells=np.array([T*L*R,T*L*V,T*U*R,T*U*V])
        D=cells.sum(axis=0)+far
        if s["read"]=="remote":
            prob *= far/D
        elif s["read"]=="local":
            prob *= cells.sum(axis=0)/D
        elif s["read"]!="any":
            prob *= cells[["pair","left","right","untagged"].index(s["read"])]/D
    return float(np.mean(prob))


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.48+.032*(i%24),.51+.027*(i%24),1.22-.025*(i%28)],
                 ratio=.338+.013*(i%31),inverse_temperature=float(q))
            for i,q in enumerate(np.linspace(.081,.337,107))]


def settings(reads):
    F=[[.59,-.74,-.64],[-.56,.71,-.28]]
    return [dict(fields=f,detune=t,read=r) for f,t,r in zip(F,[.23,-.48],reads)]


def case(reads=("left","right"),**kwargs):
    e=dict(observable="fork_record",variances=[.86,.62,.94],ratio=.61,settings=settings(reads),
           windows=[[-1.49,1.44],[-1.03,1.47],[-.91,1.22]])
    return dict(e,**kwargs)


def hidden_inputs():
    groups=dict(forked_normalizer=[case(),case(("pair","pair")),case(("remote","local")),
                                  case(("remote","remote")),case(("any","any"))],
                tag_match_classes=[case(("untagged","left")),case(("right","untagged")),case(("local","left")),
                                   case(("left","pair"))],
                warm_calibration=calibration_inputs()[::13])
    rng=np.random.default_rng(314957)
    for i in range(8):
        fields=rng.uniform(-1.01,1.01,(2,3)).tolist()
        detunes=rng.uniform(-.91,.91,2).tolist()
        e=case(variances=rng.uniform(.47,1.23,3).tolist(),ratio=float(rng.uniform(.34,.73)),
               windows=[[-1.48+.089*i,.65+.082*i],[-1.12+.011*i,1.51-.076*i],[-.91+.035*i,.76+.064*i]])
        for key, read in [("forked_normalizer",["remote",["pair","local","remote"][i%3]]),
                          ("tag_match_classes",[["left","right","local","untagged"][i%4],"pair"])]:
            groups[key].append(dict(e,settings=[dict(fields=f,detune=t,read=r) for f,t,r in zip(fields,detunes,read)]))
    return groups


def checks():
    e=case(("any","any"))
    V=TRUE_PARAMETER**2*np.array(e["variances"])
    c=np.sqrt(2*e["ratio"])/TRUE_PARAMETER
    N=40000
    coords=np.array([.76,-.54,-.63])
    log_density = c*np.sqrt(N)*coords
    ordinary=np.exp(log_density-coords**2/(2*V))*scalar_density(0,V)/np.sqrt(N)
    assert np.prod(ordinary)<1e-24
    assert np.all(ordinary[0]*ordinary[1:]>1e5)
    both=evaluate(e,TRUE_PARAMETER)
    rate=scalar_density(0,V)*np.diff(np.exp(c*np.array(e["windows"])),axis=1)[:,0]/c
    assert np.isclose(both,np.prod(rate),rtol=8e-5)
    rest=evaluate(dict(e,settings=settings(["local","any"])),TRUE_PARAMETER)
    parts=sum(evaluate(dict(e,settings=settings([k,"any"])),TRUE_PARAMETER) for k in ["pair","left","right","untagged"])
    assert np.isclose(rest,parts,atol=2e-8)
    return dict(finite_count_densities=[(ordinary[0]*ordinary[1:]).tolist(),float(np.prod(ordinary))],
                three_tag_intensity=[both,float(np.prod(rate))],tagged_hub_partition=[rest,parts])
