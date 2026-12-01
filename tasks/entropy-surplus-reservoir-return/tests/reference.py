import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER = "gain"
TRUE_PARAMETER = 1.044
CALIBRATION_SEED = 28314407
NOISE_FRACTION = .0037
X,W = leggauss(32)


def gauss(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def grid(a,b):
    return a+(b-a)*(1+X)/2,W*(b-a)/2


def evaluate(e,g):
    variances = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*sum(variances[:2])
    c = np.sqrt(2*e["ratio"])/g
    z,dz = grid(*e["root_window"])
    t,dt = grid(*e["line_window"])
    r = np.exp(-c*z)[:,None]
    tag = r*np.exp(-c*t)
    product = np.ones_like(tag)
    extra = e["extra"]
    for j,s in enumerate(e["settings"]):
        f,l = c*np.asarray(s["fields"])-s["window"]
        bulk,local = [],[]
        for k,v in enumerate(variances[1:]):
            m = l*v
            sd = np.sqrt(v)
            factor = np.exp(l*m/2-c*s["offsets"][k])
            critical = k==0 or e["surplus"]==0.

            def clipped(a,b):
                return factor*(ndtr((b-m)/sd)-ndtr((a-m)/sd)) if b>a else 0.

            def cloud(a,b):
                def mass(x):
                    low = max(a,-x) if critical else a
                    return gauss(x,variances[0])*np.exp(f*x)*clipped(low,b)
                cuts = [0.,*sorted({-x for x in [a,b] if -25.<x<0.}),25.]
                return sum(quad(mass,p,q,epsabs=2e-12)[0] for p,q in zip(cuts[:-1],cuts[1:]))

            local.append(clipped(0. if critical else -np.inf,np.inf))
            bulk.append(cloud(-np.inf,np.inf))
            if extra is not None and extra["setting"]==j and extra["bank"]==k:
                lo,hi = extra["band"]
                if extra["region"]=="local":
                    marked = r*clipped(max(0.,lo) if critical else lo,hi)
                else:
                    marked = cloud(lo,hi)
        chosen = tag*np.exp(-c*s["offsets"][0])
        den = sum(bulk)+r*sum(local)+chosen
        product *= chosen/den
        if extra is not None and extra["setting"]==j:
            product *= marked/den
    return float(gauss(0.,variances[0])*gauss(0.,variances[1])*((dz*np.exp(c*z))@(product@(dt*np.exp(c*t)))))


def predict(experiments,g):
    return np.array([evaluate(e,g) for e in experiments],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",ratio=.51,variances=[.52+.06*(i%12),.53+.056*(i%13),.74],
                 inverse_temperature=float(t)) for i,t in enumerate(np.linspace(.082,.338,105))]


def case(**updates):
    e = dict(observable="reservoir_return",ratio=.55,variances=[.73,.85,1.09],surplus=.42,
             root_window=[-.86,.68],line_window=[-.93,.69],extra=None,
             settings=[dict(fields=[.43,-.69],window=.39,offsets=[-.41,.33]),
                       dict(fields=[-.55,.46],window=-.52,offsets=[.28,-.4])])
    e.update(updates)
    return e


def hidden_inputs():
    groups = {"compensated_bank_switch":[case(),case(surplus=0.),case(surplus=.001)],
              "negative_local_surplus":[case(extra=dict(region="local",bank=1,setting=0,band=[-1.3,-.18])),
                                        case(extra=dict(region="local",bank=0,setting=0,band=[-1.3,-.18]))],
              "remote_normalization":[case(extra=dict(region="remote",bank=0,setting=0,band=[-.85,-.12])),
                                      case(extra=dict(region="remote",bank=1,setting=1,band=[-1.1,-.14]))],
              "warm_calibration":calibration_inputs()[::11]}
    rng = np.random.default_rng(226738)
    for i in range(10):
        scalars = dict(ratio=float(rng.uniform(.34,.73)),variances=rng.uniform(.51,1.23,3).tolist(),
                       surplus=[0.,1e-8,.31,.64][i%4],
                       root_window=[-1.31+.075*i,.33+.113*i],line_window=[-1.34+.094*i,.35+.102*i],
                       settings=[dict(offsets=rng.uniform(-1.03,1.03,2).tolist(),
                                      fields=rng.uniform(-1.03,1.03,2).tolist(),window=float(rng.uniform(-1.03,1.03)))
                                 for _ in range(2)])
        groups["compensated_bank_switch"].append(case(**scalars))
        groups["negative_local_surplus"].append(case(**scalars,extra=dict(region="local",bank=1,setting=i%2,
                                                                          band=[-1.4,-.15])))
        groups["remote_normalization"].append(case(**scalars,extra=dict(region="remote",bank=(i//2)%2,setting=i%2,
                                                                        band=[-1.2,-.52+.126*i])))
    return groups


def checks():
    e = case(extra=dict(region="local",bank=1,setting=0,band=[-1.3,-.18]))
    good,other,cold = predict([e,dict(e,surplus=1e-10),dict(e,surplus=0.)],TRUE_PARAMETER)
    assert good==other and good>0. and cold==0.
    first,second = predict([case(),case(surplus=0.)],TRUE_PARAMETER)
    assert 0.<first<second
    return dict(positive_surplus_invariance=[good,other],zero_surplus_negative_band=cold,
                full_thermal_competition=[first,second])
