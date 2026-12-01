from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import beta, betaincinv, betaln
from scipy.stats import qmc

PARAMETER="gain"
TRUE_PARAMETER=1.089
CALIBRATION_SEED=28316883
NOISE_FRACTION=.0037
GROUPS=("tag","sibling","cousin","remote")


@lru_cache(None)
def _probability_grid():
    return qmc.Sobol(3,scramble=True,seed=459378015).random_base2(19).T


def _log_quantile(a,b,u):
    h=betaincinv(a,b,u)
    safe=np.maximum(1e-225,h)
    scale=(np.log(u)+np.log(a)+betaln(a,b))/a
    return np.where(h<1e-225,scale,np.log(safe))


@lru_cache(maxsize=8)
def masses(parameters,order):
    rem=0.
    selected=[None]*len(order)
    for j,u in enumerate(_probability_grid()):
        a=parameters[order[j]]
        b=sum(parameters[k] for k in order[j+1:])
        selected[order[j]]=rem+_log_quantile(a,b,u)
        rem=rem+_log_quantile(b,a,1-u)
    selected[order[-1]]=rem
    return np.array(selected)


def _chosen(log_mass):
    scaled=np.exp(log_mass-log_mass.max(axis=0))
    return scaled/scaled.sum(axis=0)


def evaluate(e,gain):
    if e["observable"]=="warm_energy":
        return -e["beta"]*sum(e["variances"])*gain**2
    a,b,c=np.sqrt(2*np.array(e["ratios"]))/(gain*e["beta"])
    masks=[t["open"] for t in e["settings"]]
    order=tuple(sorted(range(4),key=lambda i:(sum(x[i] for x in masks),masks[0][i])))
    mass=masses((1-c,c-b,b-a,a),order)
    record=[_chosen(mass)]
    chosen=[]
    for t in e["settings"]:
        field=np.array([sum(t["shifts"][:k]) for k in (3,2,1,0)])
        supply=np.where(t["open"],e["beta"]*field,-np.inf)
        current=_chosen(mass+supply[:,None])
        record.append(current)
        chosen.append([q if t["read"] in ("any",group) else 0. for q,group in zip(current,GROUPS)])

    def intersection(n):
        if n==0:
            return sum(chosen[0])*sum(chosen[1])
        g0,g1=chosen
        root=sum(g0[:4-n])*sum(g1[:4-n])
        for slot in range(4-n,4):
            offset={1:(0.,0.,0.,a),2:(0.,0.,b-a,a),3:(0.,c-b,b-a,a)}[n][slot]
            depth=(a,b,c)[n-1]
            root+=g0[slot]*g1[slot]*(1-depth)/(1+offset)
        return root

    test=e["relation"]
    if test=="different_families":
        kept=intersection(0)-intersection(1)
    elif test=="different_branches":
        kept=intersection(0)-intersection(2)
    else:
        kept=intersection({"any":0,"family":1,"branch":2,"site":3}[test])
    score=1.
    for p in e["probes"]:
        scope={"site":1,"branch":2,"family":3}[p["scope"]]
        q=sum(record[p["phase"]+1][:scope])
        score*=np.exp(-((q-p["center"])/p["width"])**2/2)
    return float(np.mean(score*kept))


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs])


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.87,1.02,round(float(v),12)],ratios=[.19,.36,.59],beta=round(float(t),12))
            for v in np.linspace(.547,1.265,11) for t in np.linspace(.089,.328,8)]


def setting(read="any",open=None,shifts=None):
    return dict(read=read,open=open or [True]*4,shifts=shifts or [.52,-.38,.43])


def probe(scope,phase,center,width):
    return dict(scope=scope,phase=phase,center=center,width=width)


def sample(x=None,y=None,**kw):
    return dict(dict(observable="shutter_record",ratios=[.19,.37,.57],variances=[.72,1.12,.92],beta=2.21,
                     settings=[x or setting(),y or setting(shifts=[-.49,.57,-.42])],relation="any",probes=[]),**kw)


def hidden_inputs():
    full=[sample(setting(shifts=[.71,-.66,.53]),setting(shifts=[-.49,.73,-.68]),relation=r,
                 ratios=rates,beta=beta,probes=p)
          for rates,beta,p in (([.22,.33,.53],2.35,[probe("branch",-1,.75,.19)]),
                               ([.14,.42,.66],1.91,[probe("family",0,.56,.25),probe("site",1,.34,.19)]),
                               ([.21,.36,.62],2.48,[probe("site",-1,.63,.28),probe("family",1,.81,.24)]))
          for r in ("site","branch","family","different_branches","any")]
    shutter=[sample(setting(r,u,[.62,-.47,.34]),setting(s,v,[-.48,.71,-.59]),relation=k,
                    probes=[probe("site",-1,.47,.23),probe("branch",1,.59,.31)])
             for r,s,k in (("any","any","site"),("cousin","cousin","branch"),("remote","remote","site"),
                           ("any","sibling","branch"),("tag","cousin","family"),("any","any","different_families"))
             for u,v in (([False,True,True,True],[True,True,True,False]),
                          ([True,False,True,True],[False,True,True,True]),([True]*4,[True]*4))]
    mirrors=[sample(setting(r,shifts=[-.21,.51,.22]),setting(s,shifts=[.27,-.42,-.56]),
                    probes=[probe("family",-1,.49,.36),probe("site",0,.54,.19),probe("branch",1,.37,.36)],relation=k)
             for r,s,k in (("remote","remote","family"),("remote","any","branch"),("sibling","cousin","family"),
                           ("cousin","cousin","site"),("tag","sibling","branch"))]
    extra=[]
    for i in range(13):
        j=i%4
        mask=[[False,True,True,False],[True,False,True,False],
              [False,True,False,True],[False,True,True,False]][j]
        extra.append(sample(
            setting(["sibling","tag","remote","cousin"][j],mask,[.78,.78,-.78]),
            setting(["cousin","cousin","sibling","sibling"][j],mask,[.78,.78,.78]),
            ratios=[.23-.006*i,.43-.007*i,.52+.010*i],
            beta=2.49-.046*i,relation=["any","family","different_families","any"][j],
            probes=[] if i<2 else [probe(["family","branch","site"][i%3],i%3-1,.31+.03*i,.33+.015*i)]))
    return dict(nested_overlap_moments=full, shuttered_groups=shutter, three_depth_probes=mirrors,
                resolved_small_retained_groups=extra)


def checks():
    g=TRUE_PARAMETER
    e=sample(setting(shifts=[0.,0.,0.]),setting(shifts=[0.,0.,0.]))
    rates=np.sqrt(2*np.array(e["ratios"]))/(g*e["beta"])
    recurrence=[evaluate(dict(e,relation=x),g) for x in ("family","branch","site")]
    assert np.allclose(recurrence,1-rates,rtol=0.,atol=7e-5)
    chosen=sample(setting(open=[True,True,True,False]),setting(open=[False,True,True,False]))
    assert abs(evaluate(dict(chosen,relation="family"),g)-1.)<2e-12
    results=[evaluate(dict(chosen,relation=x),g) for x in ("branch","different_branches")]
    assert abs(sum(results)-1)<2e-12
    narrow=hidden_inputs()["resolved_small_retained_groups"][0]
    a,b,c=np.sqrt(2*np.array(narrow["ratios"]))/(g*narrow["beta"])
    x,y=c-b,b-a
    d=np.exp(narrow["beta"]*.78)
    exact=quad(lambda t:d*t*(1-t)/(1-t+d*t)**2,0.,1.,
               weight='alg',wvar=(x-1,y-1),epsabs=2e-10)[0]/beta(x,y)
    resolved=evaluate(narrow,g)
    assert abs(resolved-exact)<1.2e-5 and abs(exact-.02246438142073244)<1e-9,(resolved,exact)
    return dict(unchanged_system_overlap_probabilities=recurrence,exact_overlap_probabilities=(1-rates).tolist(),
                fixed_family_branch_partition=results,repaired_shutter=resolved,exact_repaired_shutter=exact)
