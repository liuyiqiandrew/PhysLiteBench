import numpy as np
from scipy.integrate import quad
from scipy.special import gamma,erf

PARAMETER="gain"
TRUE_PARAMETER=1.084
CALIBRATION_SEED=28315002
NOISE_FRACTION=.0037


def normal(z,v):
    return np.exp(-z*z/(2*v))/np.sqrt(2*np.pi*v)


def evaluate(e,g):
    V=g*g*np.array(e["variances"])
    if e["observable"]=="warm_energy":
        return -V.sum()*e["inverse_temperature"]
    F,L=V
    beta=np.sqrt(2*e["ratio"])/g
    r=beta*e["hub_field"]
    s=beta*e["pair_field"]
    def paired(x):
        def integrand(y):
            ratio=erf((x+y/2)/np.sqrt(L))
            return normal(y-2*L*s,2*L)*ratio
        return normal(x-F*r,F)*quad(integrand,-x,np.inf,epsabs=1e-10)[0]
    B=quad(paired,0,np.inf,epsabs=1e-10)[0]*np.exp(F*r*r/2+L*s*s)/2
    D=F+4*L
    sigma=F-F**2/D
    alpha=np.sqrt((F+L)/D)
    beta_d=alpha*beta
    h=beta_d*e["double_field"]
    shift=h*sigma
    t=normal(0.,D)*gamma(1-alpha)*np.exp((shift**2)/(2*sigma)-beta_d*e["offset"])/beta_d
    p=quad(lambda z:np.exp(-z-B*(z/t)**(1/alpha)),0,np.inf,epsabs=3e-11)[0]
    if e["observable"]=="split_fraction":
        return 1.-p
    if e["bridge_band"] is not None:
        band=quad(lambda z:normal(z-shift,sigma),*e["bridge_band"],epsabs=1e-12)[0]
        p*=band
    return float(p*(1-alpha) if e["observable"]=="double_echo" else p)


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.491+.031*(i%24),1.217-.027*(i%25)],
                 ratio=.336+.014*(i%29),inverse_temperature=float(t))
            for i,t in enumerate(np.linspace(.081,.337,108))]


def case(obs="double_fraction",**kwargs):
    e=dict(observable=obs,variances=[.94,.73],ratio=.62,hub_field=.81,pair_field=-.64,double_field=.83,
           offset=.36,bridge_band=[-.71,.88])
    if obs=="split_fraction":
        e["bridge_band"]=None
    return dict(e,**kwargs)


def hidden_inputs():
    out=dict(competing_split_sector=[case("split_fraction"),case("split_fraction",offset=.99),
                                     case("split_fraction",hub_field=-.86,pair_field=-.96,offset=-.89),
                                     case(bridge_band=None),case("double_echo",bridge_band=None)],
             double_bridge_return=[case("double_echo"),case(bridge_band=[-1.43,-.04]),
                                   case("double_echo",bridge_band=[.26,1.43]),
                                   case("double_echo",variances=[.48,1.22],double_field=-.93)],
             warm_calibration=calibration_inputs()[::12])
    rng=np.random.default_rng(576820)
    for i in range(8):
        args=dict(variances=rng.uniform(.49,1.22,2).tolist(),ratio=float(rng.uniform(.33,.73)),
                  hub_field=float(rng.uniform(-1.01,1.01)),pair_field=float(rng.uniform(-1.01,1.01)),
                  double_field=float(rng.uniform(-1.01,1.01)),offset=float(rng.uniform(-1.01,1.01)))
        out["competing_split_sector"].append(case("split_fraction",**args))
        out["double_bridge_return"].append(case(["double_echo","double_fraction"][i%2],**args,
                                               bridge_band=[-1.49+.19*i,.79+.102*i]))
    return out


def checks():
    e=case(bridge_band=None)
    g=TRUE_PARAMETER
    F,L=g*g*np.array(e["variances"])
    V=F+4*L
    beta=np.sqrt(2*e["ratio"])/g
    alpha=np.sqrt((F+L)/V)
    c=beta*alpha
    N=200_000
    u=.41
    z=u+np.log(N)/(2*c)
    scaled=normal(0,V)*np.exp(c*u-z*z/(2*N*V))
    target=normal(0,V)*np.exp(c*u)
    assert abs(scaled/target-1)<.001
    p,a,s=predict([e,dict(e,observable="double_echo"),dict(e,observable="split_fraction")],g)
    assert abs(p+s-1)<1e-10 and abs(a-(1-alpha)*p)<1e-10
    return dict(finite_compensated_density=[scaled,target],ray_partition=[p,s],same_orbital=[a,(1-alpha)*p])
