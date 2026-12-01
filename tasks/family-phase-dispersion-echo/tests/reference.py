import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER="gain"
TRUE_PARAMETER=1.073
CALIBRATION_SEED=28315178
NOISE_FRACTION=.0037


def band(b):
    return [-np.inf,np.inf] if b is None else b


def density(q,V):
    return np.exp(-q*q/(2*V))/np.sqrt(2*np.pi*V)


def cintegral(f,a,b):
    return quad(lambda x:f(x).real,a,b,epsabs=1e-11)[0]+1j*quad(lambda x:f(x).imag,a,b,epsabs=1e-11)[0]


def evaluate(e,gain):
    V=gain**2*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -V.sum()*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/gain
    R=V[0]/V.sum()
    sig=np.sqrt(R*V[1])
    G,L,F,D,P=[],[],[],[],[]
    for s in e["settings"]:
        H=c*np.array(s["fields"])-s["detune"]
        M=V*H
        z=quad(lambda q:density(q-M.sum(),V.sum())*ndtr((M[0]+R*(q-M.sum()))/sig),0,np.inf)[0]
        G.append(z*np.exp(M@H/2))
        p=lambda y:np.exp(H[1]*y-y*y/(2*V[1]))*density(0,V[1])
        L.append(quad(p,0,np.inf)[0])
        lo,hi=band(s["leaf_band"])
        lo=max(0.,lo)
        F.append(0j if hi<=lo else cintegral(lambda y:p(y)*np.exp(1j*s["slopes"][1]*y),lo,hi))
        D.append(H[0]-H[1])
        P.append(s["slopes"][0]-s["slopes"][1])
    a,b=e["settings"]
    eps=a["phase"]-b["phase"]
    m=a["family_amplitude"]*b["family_amplitude"]
    n=m+a["site_amplitude"]*b["site_amplitude"]
    xlow,xhigh=np.array([band(s["root_band"]) for s in [a,b]]).T
    ylow,yhigh=np.array([band(s["leaf_band"]) for s in [a,b]]).T
    L0,H0=max(xlow),min(xhigh)
    low,high=max(0.,L0,-min(yhigh)),min(H0,-max(ylow))

    def ratio(slope):
        return lambda q:1/(slope[1]*(1-q)+slope[0]*q)
    val=0j
    if L0<=0<=H0:
        norms=np.array(G)/L
        at=1/(1+norms[0])
        xlo=0. if H0>0 else at
        xhi=1. if L0<0 else at
        constant=quad(ratio(norms),xlo,xhi,epsabs=1e-12)[0]
        val+=m*density(0,V[0])*constant*F[0]*F[1].conjugate()/(c*L[0]*L[1])
    clip_var=V[0]*V[1]/V.sum()
    high=min(high,max(0.,max(D))*clip_var+12*np.sqrt(clip_var))
    if high>low:
        def root(x):
            norms=np.array(G)*np.exp(-np.array(D)*x)
            small,large=sorted(norms)
            rel=small/large
            top=30-np.log(rel)
            def share(t):
                return np.exp(-t)/(rel+(1-rel)*np.exp(-t))
            occupancy=quad(share,0,top,epsabs=1e-11)[0]/large
            return (np.exp(-(1/V[0]+1/V[1])*x*x/2+1j*(P[0]-P[1])*x)
                    *density(0,V[0])*density(0,V[1])*occupancy)
        val+=n*cintegral(root,low,high)/c
    val*=np.exp(1j*eps)
    return float(val.real if e["observable"]=="echo_real" else val.imag)


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.51+.032*(i%23),1.219-.028*(i%25)],
                 ratio=.338+.015*(i%27),inverse_temperature=float(x))
            for i,x in enumerate(np.linspace(.081,.337,106))]


def setting(f,d,p,s,a,b,x=None,y=None):
    return dict(fields=f,detune=d,phase=p,slopes=s,family_amplitude=a,site_amplitude=b,root_band=x,leaf_band=y)


def case(obs="echo_real",**kwargs):
    e=dict(observable=obs,variances=[.69,.94],ratio=.61,
           settings=[setting([.67,-.52],.31,.53,[.69,-.74],.74,.86),
                     setting([-.58,.71],-.46,-.38,[-.49,.51],.64,.78)])
    return dict(e,**kwargs)


def hidden_inputs():
    a,b=case()["settings"]
    out=dict(pooled_line_coherence=[case(),case("echo_imag"),case(settings=[dict(a,family_amplitude=0.),dict(b,family_amplitude=0.)]),
                                    case("echo_imag",settings=[dict(a,root_band=[.22,1.48],leaf_band=[-1.37,-.14]),b]),
                                    case(settings=[dict(a,root_band=[-.96,0.]),dict(b,root_band=[0.,1.21])])],
             diffuse_sibling_phases=[case(settings=[dict(a,site_amplitude=0.,root_band=[-1.29,0.]),b]),
                                     case("echo_imag",settings=[dict(a,leaf_band=[.04,1.15]),dict(b,leaf_band=[.22,1.45])]),
                                     case(settings=[dict(a,root_band=[-1.31,0.],site_amplitude=.34),b]),
                                     case("echo_imag",settings=[dict(a,root_band=[0.,1.29]),dict(b,leaf_band=[.11,1.52])])],
             warm_calibration=calibration_inputs()[::12])
    rng=np.random.default_rng(543982)
    for i in range(8):
        s=[setting(rng.uniform(-1.,1.,2).tolist(),float(rng.uniform(-1.,1.)),float(rng.uniform(-2.91,2.92)),
                   rng.uniform(-1.4,1.4,2).tolist(),float(rng.uniform(.49,.95)),float(rng.uniform(.54,.94))) for j in range(2)]
        e=case(["echo_real","echo_imag"][i%2],variances=rng.uniform(.51,1.22,2).tolist(),ratio=float(rng.uniform(.33,.74)),settings=s)
        a,b=s
        out["pooled_line_coherence"].append(dict(e,settings=[dict(a,leaf_band=[-1.48+.072*i,.62+.112*i]),
                                                              dict(b,root_band=[.03+.06*i,1.52])]))
        out["diffuse_sibling_phases"].append(dict(e,settings=[dict(a,root_band=[-1.1,0.],leaf_band=[.03+.073*i,1.49]),
                                                              dict(b,leaf_band=[-.58,1.22])]))
    return out


def checks():
    e=case()
    u=[dict(p,phase=0.,slopes=[0.,0.],family_amplitude=1.,site_amplitude=0.) for p in e["settings"]]
    same=[dict(a,site_amplitude=1.,family_amplitude=0.) for a in u]
    all_value=evaluate(dict(e,settings=u),TRUE_PARAMETER)
    same_value=evaluate(dict(e,settings=same),TRUE_PARAMETER)
    pair_value=evaluate(dict(e,settings=[dict(u[0],root_band=[-1.45,0.]),u[1]]),TRUE_PARAMETER)
    zero=evaluate(dict(e,settings=[dict(u[0],root_band=[-1.45,0.]),dict(u[1],root_band=[0.,1.3])]),TRUE_PARAMETER)
    assert 0<same_value<all_value and 0<pair_value<all_value-same_value and zero==0.
    return dict(coherence_partition=[all_value,same_value,all_value-same_value],negative_root_siblings=pair_value,opposite_sign_gate=zero)
