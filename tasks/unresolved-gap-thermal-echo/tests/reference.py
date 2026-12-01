import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER="gain"
TRUE_PARAMETER=1.066
CALIBRATION_SEED=28314925
NOISE_FRACTION=.0037


def density(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def evaluate(e,g):
    V=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -V.sum()*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    S=V.sum()
    mix=V[0]/S
    sd=np.sqrt(mix*V[1])
    bulk=[]
    local=[]
    rays=[]
    for j in range(2):
        x,y=c*np.array(e["fields"][j])-e["detunes"][j]
        m,n=V[0]*x,V[1]*y
        b=quad(lambda q:density(q-m-n,S)*ndtr((m+mix*(q-m-n))/sd),0,np.inf,epsabs=2e-12)[0]
        bulk.append(np.exp((m*x+n*y)/2)*b)
        local.append(np.exp(n*y/2)*ndtr(n/np.sqrt(V[1])))
        rays.append(y)
    lo,hi=np.array(e["y_windows"]).T
    a,b=e["gap_window"]
    different=0.
    if e["relation"]!="same" and min(hi)>max(0,*lo):
        different=(b-a)*quad(lambda y:density(y,V[1])**2*np.exp(sum(rays)*y),max(0,*lo),min(hi),epsabs=2e-12)[0]
    equal_possible=e["relation"]!="different" and a<=0<=b
    positive=max(lo)<=0 and min(hi)>0
    negative=max(lo)<0 and min(hi)>=0

    def integrand(t):
        R=np.exp(-c*t)
        a,b=np.array(bulk)+R*np.array(local)
        part=R*R/(a*b)*different
        if equal_possible:
            at_zero=R/(a+R)
            if positive:
                part+=density(0,V[1])*R/c*quad(lambda p:1/(b*(1-p)+a*p),0,at_zero,epsabs=1e-12)[0]
            if negative:
                part+=density(0,V[1])*R/c*quad(lambda p:1/(b*(1-p)+a*p),at_zero,1,epsabs=1e-12)[0]
        return part*density(0,V[0])*np.exp(c*t)
    return float(quad(integrand,*e["family_window"],epsabs=1e-11)[0])


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.51+.0285*(i%23),1.21-.026*(i%25)],
                 ratio=.335+.0165*(i%24),inverse_temperature=float(x))
            for i,x in enumerate(np.linspace(.081,.336,106))]


def case(**kwargs):
    e=dict(observable="gap_record",variances=[.67,.91],ratio=.59,family_window=[-1.39,1.46],
           fields=[[.83,-.44],[-.56,.72]],detunes=[-.19,.52],y_windows=[[0.,1.43],[0.,1.16]],
           gap_window=[-.58,.92],relation="unresolved")
    return dict(e,**kwargs)


def hidden_inputs():
    out=dict(microscopic_sign_aperture=[case(),case(relation="same"),case(y_windows=[[-1.54,0.],[0.,1.24]]),
                                       case(y_windows=[[-1.24,0.],[-1.28,0.]]),
                                       case(y_windows=[[-.77,0.],[0.,.79]],relation="same"),
                                       case(gap_window=[0.,.76],y_windows=[[0.,1.22],[-.84,.94]])],
             unresolved_energy_gaps=[case(relation="different"),case(gap_window=[.18,1.26]),
                                     case(y_windows=[[.15,1.31],[.27,1.39]]),
                                     case(y_windows=[[-1.45,.87],[-1.25,1.49]]),
                                     case(relation="same",gap_window=[.07,.53])],
             warm_calibration=calibration_inputs()[::12])
    rng=np.random.default_rng(735164)
    for i in range(8):
        e=case(variances=rng.uniform(.51,1.23,2).tolist(),ratio=float(rng.uniform(.33,.73)),
               fields=rng.uniform(-1.,1.,(2,2)).tolist(),detunes=rng.uniform(-1.,1.,2).tolist(),
               family_window=[-1.47+.123*i,.75+.079*i],gap_window=[-1.52+.12*i,.34+.166*i])
        ws=[[[0.,1.32],[-.86,1.27]], [[-.99,0.],[-1.11,0.]], [[0.,1.32],[-1.11,0.]]][i%3]
        out["microscopic_sign_aperture"].append(dict(e,y_windows=ws))
        out["unresolved_energy_gaps"].append(dict(e,y_windows=[[-.88,1.34],[.01+.081*i,1.14+.052*i]],
                                                relation=["different","unresolved"][i%2]))
    return out


def checks():
    e=case()
    p,q,r=predict([dict(e,relation=m) for m in ["unresolved","same","different"]],TRUE_PARAMETER)
    assert abs(p-q-r)<1e-12
    V=TRUE_PARAMETER**2*e["variances"][1]
    n=400_000
    a,b=.31,1.01
    h,k=e["gap_window"]
    def f(y):return density(y,V)*np.exp(.36*y)
    def t(y):return density(y,V)*np.exp(-.84*y)
    finite=quad(lambda y:f(y)*quad(lambda d:t(y+d/np.sqrt(n)),h,k)[0],a,b)[0]
    limit=(k-h)*quad(lambda y:f(y)*t(y),a,b)[0]
    assert abs(finite/limit-1)<.002
    zero=evaluate(case(y_windows=[[-1.1,0.],[0.,1.22]]),TRUE_PARAMETER)
    assert zero==0.
    return dict(nearly_equal_distinct_frequency=[finite,limit],label_partition=[p,q+r],opposing_signed_apertures=zero)
