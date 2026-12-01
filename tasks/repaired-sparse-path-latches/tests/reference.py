import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER="gain"
TRUE_PARAMETER=1.084
CALIBRATION_SEED=28315897
NOISE_FRACTION=.0037
S,W=leggauss(35)
KEYS=("neither","row","middle","both")


def restricted(V,h,k0,k1,clip):
    v0,v1,v2=V
    x0,x1,x2=V*h
    common=np.exp(V*h*h/2)
    drift=lambda x,m,s: np.exp(-(x-m)**2/(2*s))/np.sqrt(2*np.pi*s)
    left,right=clip
    def read(a,b):
        if b<=a:
            return 0.
        s=np.sqrt(v2)
        return common[2]*(ndtr((x2-a)/s)-ndtr((x2-b)/s))
    def outer(a):
        return common[0]*ndtr((x0-a)/np.sqrt(v0))
    def middle(y):
        return common[1]*drift(y,x1,v1)
    def selected(y):
        least=max(0.,k1-y,left)
        if least>=right:
            return 0.
        low=max(least,k1)
        direct=read(low,right)*outer(max(0.,k0-y))
        high=min(k1,right)
        if high>least:
            change=k0+k1-y
            edges=sorted({least,high,*([change] if least<change<high else [])})
            def inner(z):
                return common[2]*drift(z,x2,v2)*outer(max(0.,k0+k1-y-z))
            direct+=sum(quad(inner,a,b,epsabs=1e-11)[0] for a,b in zip(edges[:-1],edges[1:]))
        return middle(y)*direct
    def integrate(fn,lo,stops):
        edges=sorted({lo,np.inf,*[x for x in stops if lo<x<np.inf]})
        return sum(quad(fn,x,y,epsabs=1e-11)[0] for x,y in zip(edges[:-1],edges[1:]))
    ordinary=integrate(selected,0.,[k0,k1,k0+k1,k1-left,k1-right,k0+k1-left,k0+k1-right])
    row=integrate(lambda y: middle(y)*read(max(0.,left,k0+k1-y),right),k0,
                  [k0+k1,k0+k1-left,k0+k1-right])
    col=read(max(k1,left),right)
    return np.array([ordinary,row,outer(k0)*col,col])


def evaluate(e,g):
    if e["observable"]=="warm_energy":
        return -g*g*e["variance"]*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    V=g*g*np.asarray(e["variances"])
    k0,k1=np.asarray(e["attenuation"])/c
    populations=[]
    axes=[]
    for (a,b) in (e["row_window"],e["middle_window"]):
        exp0,exp1=np.exp(c*np.array([a,b]))
        populations.append((exp1-exp0)/c)
        axes.append(1/((exp1+exp0)/2+(exp1-exp0)*S/2))
    weights=np.array([np.ones((len(S),len(S))),np.broadcast_to(axes[0][:,None],(len(S),len(S))),
                   np.broadcast_to(axes[1][None,:],(len(S),len(S))),axes[0][:,None]*axes[1][None,:]])
    result=1.
    for s in e["settings"]:
        h=c*np.asarray(s["fields"])-s["detune"]
        full=restricted(V,h,k0,k1,(-np.inf,np.inf))
        read=s["read"]
        scene=restricted(V,h,k0,k1,read["band"] or (-np.inf,np.inf))
        full[-1]*=np.exp(-c*s["penalty_offset"]-s["detune"]*k0)
        scene[-1]*=np.exp(-c*s["penalty_offset"]-s["detune"]*k0)
        scene*=np.array([read["region"] in ("any",r) for r in KEYS])
        norm=np.sum(full[:,None,None]*weights,axis=0)
        measured=np.sum(scene[:,None,None]*weights,axis=0)
        result=result*(measured/norm)
    coef=np.prod(populations)/(2*np.pi*np.sqrt(V[0]*V[1]))
    return float(coef*W@result@W/4)


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    r=np.random.default_rng(951781)
    return [dict(observable="warm_energy",variance=float(v),ratio=float(q),inverse_temperature=float(t))
            for t,v,q in zip(np.linspace(.089,.339,104),r.uniform(.522,1.278,104),r.uniform(.321,.759,104))]


def setting(region="any",band=None,**kw):
    s=dict(fields=[.61,-.48,-.33],detune=.24,penalty_offset=-.43,
           read=dict(region=region,band=band))
    return dict(s,**kw)


def case(r0="any",r1="any",**kw):
    e=dict(observable="path_record",variances=[.68,.87,.95],ratio=.57,attenuation=[.79,.95],
           row_window=[-.81,.74],middle_window=[-.62,.81],
           settings=[setting(r0),setting(r1,fields=[-.19,.31,.64],detune=-.3,penalty_offset=.38)])
    return dict(e,**kw)


def hidden_inputs():
    A=[case(r,"any") for r in KEYS]+[case("any",r) for r in KEYS]
    A.extend([case("neither","neither",attenuation=[1.09,1.09]),
              case("row","middle",attenuation=[1.04,.32]),case("middle","row",attenuation=[.31,1.05]),
              case("both","both",attenuation=[1.04,1.08])])
    B=[case(settings=[setting("neither",[.07,.41]),setting("any",[.0,.31])]),
       case(settings=[setting("row",[.07,.53]),setting("neither",[.13,1.34])]),
       case(settings=[setting("middle",[.0,.41]),setting("any")]),
       case(settings=[setting("both",[.76,1.42]),setting("row",[.19,1.48])]),
       case(settings=[setting("both",[.76,1.42],detune=-1.02),setting("middle",[.75,1.59],detune=.91)]),
       case(settings=[setting("any",[.03,.83],detune=.51),setting("both",[.59,.83],detune=-.63)]),
       case(settings=[setting("neither",[-1.42,-.03]),setting("any")])]
    rng=np.random.default_rng(634031)
    for i in range(8):
        z=dict(variances=rng.uniform(.522,1.278,3).tolist(),ratio=float(rng.uniform(.325,.758)),
               attenuation=rng.uniform(.244,1.106,2).tolist(),row_window=[-.94+.066*i,.44+.089*i],
               middle_window=[-.87+.057*i,.48+.083*i])
        info=[dict(fields=rng.uniform(-1.052,1.052,3).tolist(),detune=float(rng.uniform(-1.052,1.052)),
                   penalty_offset=float(rng.uniform(-1.052,1.052))) for _ in range(2)]
        reads=[KEYS[i%4],KEYS[(i+2)%4]]
        A.append(case(settings=[setting(r,**d) for r,d in zip(reads,info)],**z))
        B.append(case(settings=[setting("any" if j==1 else r,[.041+.056*i,1.32+.038*i],**d)
                                for j,(r,d) in enumerate(zip(reads,info))],**z))
    return dict(shared_link_feasibility=A,repaired_bond_and_column_reads=B,
                warm_energy_calibration=calibration_inputs()[::14])


def checks():
    g=TRUE_PARAMETER
    e=case()
    c=np.sqrt(2*e["ratio"])/g
    k,l=np.array(e["attenuation"])/c
    readings=[]
    for N in (16,64,256):
        square=np.sqrt(N)
        probabilities=np.exp(-np.asarray(e["attenuation"])*square)
        a,b,d=np.exp(c*square*np.array([.9,.81,1.22]))
        p,q=probabilities
        exact=((1-p)/(a*p)+(1-q)/(d*q)+(1-p)*(1-q)/(a*p*d*q))/b
        a,b,d=np.exp(c*square*np.array([.06,.07,k+l+.24]))
        pair_availability=a*b*p
        full_availability=a*b*d*p*q
        readings.append((exact,pair_availability,full_availability))
    assert readings[-1][0]<readings[0][0] and readings[-1][1]<readings[0][1] and readings[-1][2]>readings[0][2]
    assert abs(evaluate(e,g)-sum(evaluate(case(r,"any"),g) for r in KEYS))<1e-10
    test=case(settings=[setting("both",[0.,.1]),setting("any")])
    assert evaluate(test,g)==0.
    config=e["settings"][0]
    d=config["detune"]
    offset=config["penalty_offset"]
    x=[np.exp(-(c+d/np.sqrt(N))*(k*np.sqrt(N)+offset)+e["attenuation"][0]*np.sqrt(N))
       for N in (64,2048,65536)]
    scaled=np.exp(-d*k-c*offset)
    assert abs(x[-1]-scaled)<.002
    return dict(finite_link_variance_and_counts=readings,penalty_finite_values=x,
                penalty_limit=scaled)
