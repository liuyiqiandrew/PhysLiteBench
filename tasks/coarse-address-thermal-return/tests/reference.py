import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER="gain"
TRUE_PARAMETER=1.075
CALIBRATION_SEED=28315201
NOISE_FRACTION=.0037


def bounds(item):
    return [-np.inf,np.inf] if item is None else item


def evaluate(e,g):
    V=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -V.sum()*e["inverse_temperature"]
    beta=np.sqrt(2*e["ratio"])/g
    gamma=e["color_exponent"]
    if gamma==0.:
        return 0.
    s0,s1=e["settings"]
    H=np.array([beta*np.array(s["fields"])-s["detune"] for s in [s0,s1]])
    M=H[0]*V
    var=V.sum()
    f=V[0]/var
    cond=np.sqrt(f*V[1])
    normal=quad(lambda t:np.exp(-(t-M.sum())**2/(2*var))*ndtr((M[0]+f*(t-M.sum()))/cond),
                0,np.inf,epsabs=1e-11)[0]*np.exp(M@H[0]/2)/np.sqrt(2*np.pi*var)
    xx=np.array([bounds(s["root_band"]) for s in [s0,s1]])
    yy=np.array([bounds(s["leaf_band"]) for s in [s0,s1]])
    L,R=max(xx[:,0]),min(xx[:,1])
    def cloud(g,lo,hi):
        lo=max(0.,lo)
        return 0. if hi<=lo else quad(lambda y:np.exp(g*y-y*y/(2*V[1])),lo,hi,epsabs=1e-12)[0]/np.sqrt(2*np.pi*V[1])
    dis=0.
    if L<=0<R and e["relation"]!="same":
        dis=cloud(H[0,1],*yy[0])*cloud(H[1,1],*yy[1])/cloud(H[1,1],0,np.inf)/np.sqrt(2*np.pi*V[0])
    same=0.
    l,h=max(L,0.,-min(yy[:,1])),min(R,-max(yy[:,0]))
    if h>l and e["relation"]!="different":
        d=H[0,0]-H[0,1]
        center=d*cond*cond
        signed=ndtr((h-center)/cond)-ndtr((l-center)/cond)
        same=signed*np.exp(center*d/2)/np.sqrt(2*np.pi*var)
    return float(gamma*(dis+same)/(beta*normal))


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.506+.032*(i%23),1.218-.027*(i%25)],
                 ratio=.334+.0147*(i%28),inverse_temperature=float(q))
            for i,q in enumerate(np.linspace(.081,.337,106))]


def setting(h,d,x=None,y=None):
    return dict(fields=h,detune=d,root_band=x,leaf_band=y)


def case(**kwargs):
    e=dict(observable="address_record",variances=[.74,.91],ratio=.61,color_exponent=.34,relation="either",
           settings=[setting([.69,-.51],.29),setting([-.62,.71],-.46)])
    return dict(e,**kwargs)


def hidden_inputs():
    a,b=case()["settings"]
    out=dict(repeated_address_paths=[case(),case(relation="same"),case(relation="different"),case(color_exponent=0.),
                                     case(settings=[dict(a,root_band=[-.93,0.]),b]),
                                     case(settings=[dict(a,root_band=[.36,1.46],leaf_band=[-1.31,-.08]),b])],
             different_siblings=[case(relation="different",settings=[dict(a,leaf_band=[.23,1.18]),dict(b,leaf_band=[.41,1.15])]),
                                 case(relation="different",settings=[dict(a,root_band=[0.,1.49]),b]),
                                 case(relation="different",settings=[a,dict(b,leaf_band=[-1.36,-.24])]),
                                 case(relation="same",settings=[a,dict(b,leaf_band=[.11,1.46])])],
             warm_calibration=calibration_inputs()[::12])
    rng=np.random.default_rng(648621)
    for i in range(8):
        f=[setting(rng.uniform(-1.,1.,2).tolist(),float(rng.uniform(-1.,1.))) for j in range(2)]
        a,b=f
        e=case(variances=rng.uniform(.50,1.23,2).tolist(),ratio=float(rng.uniform(.33,.74)),
               color_exponent=.164+.037*i,settings=f,relation=["either","same"][i%2])
        out["repeated_address_paths"].append(dict(e,settings=[dict(a,leaf_band=[-1.49+.087*i,.37+.103*i]),b]))
        out["different_siblings"].append(dict(e,relation="different",settings=[dict(a,root_band=[0.,1.51],
                                                      leaf_band=[.042+.109*i,1.49]),dict(b,leaf_band=[.022,1.36-.071*i])]))
    return out


def checks():
    e=case()
    g=TRUE_PARAMETER
    p,q,r=predict([dict(e,relation=k) for k in ["either","same","different"]],g)
    assert abs(p-q-r)<1e-12
    # Check the exact two-denominator line integral at increasing log-size.
    B0,B1,P0,P1=.71,1.31,.94,.62
    gamma=e["color_exponent"]
    def finite(T):
        x,y=B0/P0,B1/P1*np.exp(-gamma*T)
        return (gamma+np.log(B0*P1/(B1*P0))/T)/(P0*P1*(x-y))
    target=gamma/(B0*P1)
    a,b=finite(120),finite(6000)
    assert abs(b-target)<.003*abs(target)
    return dict(address_overlap_partition=[p,q+r],normalized_log_window=[a,b,target])
