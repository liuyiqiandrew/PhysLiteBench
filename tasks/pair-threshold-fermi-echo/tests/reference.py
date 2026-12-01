import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr

PARAMETER="gain"
TRUE_PARAMETER=1.078
CALIBRATION_SEED=28314969
NOISE_FRACTION=.0037


def evaluate(e,g,N=None):
    V=g*g*e["v"]
    if e["observable"]=="warm_energy":
        return -V*e["inverse_temperature"]
    c=np.sqrt(2*e["ratio"])/g
    k=1/np.sqrt(2*np.pi*V)
    p,q=e["minimum_window"]
    l,h=e["sum_window"]
    lims=[]
    for s in e["settings"]:
        tilt=c*s["field"]-s["detune"]
        B=quad(lambda y:k*np.exp(-y*y/(2*V)+tilt*y),0,np.inf,epsabs=1e-11)[0]
        lims.append((s,B,np.exp(c*np.array(s["boosts"]))))

    def pair_prob(z,w):
        A=np.exp(-c*np.array([z,w]))
        rate=np.exp(-k/c*np.exp(c*(h-z)))*np.exp(c*(w+z))*k*k
        if N is not None:
            a=np.log(N)/(2*c)
            count=np.exp(N*c*c*V/2+log_ndtr((h-z+a-N*c*V)/np.sqrt(N*V)))
            rate=np.exp(-count+c*(w+z)-((a+z)**2+(a+w)**2)/(2*N*V))*k*k
        for s,B,m in lims:
            x,y=A*m
            pair=x*y*np.exp(-c*s["interaction"])
            W=[pair,x*B,y*B,B**2/2]
            key=s["read"]
            if key!="any":
                rate*=W[["both","lower","higher","neither"].index(key)]/sum(W)
        return rate

    def density_sum(s):
        a=max(0.,s-2*q)
        b=s-2*p
        if b<=a:
            return 0.
        return .5*quad(lambda d:pair_prob((s-d)/2,(s+d)/2),a,b,epsabs=1e-11)[0]
    points=[2*x for x in [p,q] if l<2*x<h]
    return float(quad(density_sum,l,h,points=points,epsabs=1e-11)[0])


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",v=.512+.0307*(i%23),ratio=.339+.015*(i%27),
                 inverse_temperature=float(q)) for i,q in enumerate(np.linspace(.081,.338,106))]


def setting(mode,f,q,b,J):
    return dict(read=mode,field=f,detune=q,boosts=b,interaction=J)


def case(reads=("both","higher"),**kwargs):
    e=dict(observable="fermi_echo",v=.74,ratio=.61,minimum_window=[-1.43,.94],sum_window=[-1.22,1.36],
           settings=[setting(reads[0],.58,-.32,[.61,-.72],.67),setting(reads[1],-.55,.47,[-.43,.91],-.52)])
    return dict(e,**kwargs)


def hidden_inputs():
    out=dict(pair_count_void=[case(("any","any")),case(("any","any"),sum_window=[.04,1.51]),
                              case(("any","any"),minimum_window=[-1.47,-.92]),case(("neither","any")),
                              case(("any","any"),minimum_window=[.8,1.17],sum_window=[-.81,.92])],
             promoted_fermion_pair=[case(),case(("lower","higher")),case(("both","both")),
                                     case(("neither","neither")),case(("lower","any"),sum_window=[-1.44,-.28])],
             warm_calibration=calibration_inputs()[::12])
    rng=np.random.default_rng(56932)
    for i in range(8):
        e=case(v=float(rng.uniform(.50,1.21)),ratio=float(rng.uniform(.34,.74)),
               minimum_window=[-1.48+.108*i,.93-.051*i],sum_window=[-1.33+.13*i,.39+.154*i])
        if i%2<1:
            out["pair_count_void"].append(dict(e,settings=[dict(s,read="any") for s in e["settings"]]))
        else:
            out["pair_count_void"].append(dict(e,settings=[dict(e["settings"][0],read="any"),e["settings"][1]]))
        params=rng.uniform(-.98,.99,(2,5))
        modes=[["both","lower","neither","higher"][i%4],["higher","both","lower","neither"][i%4]]
        out["promoted_fermion_pair"].append(dict(e,settings=[setting(mode,p[0],p[1],p[2:4].tolist(),p[4])
                                                           for mode,p in zip(modes,params)]))
    return out


def checks():
    e=case(("any","any"))
    a=evaluate(e,TRUE_PARAMETER,15000)
    b=evaluate(e,TRUE_PARAMETER,280000)
    c=evaluate(e,TRUE_PARAMETER)
    assert abs(b-c)<.001*max(.02,c)
    whole=evaluate(case(("any","higher")),TRUE_PARAMETER)
    split=sum(evaluate(case((s,"higher")),TRUE_PARAMETER) for s in ["both","lower","higher","neither"])
    assert abs(whole-split)<1e-10
    return dict(finite_exact_pair_count=[a,b,c],canonical_pair_partition=[whole,split])
