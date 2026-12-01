import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER = "gain"
TRUE_PARAMETER = 1.081
CALIBRATION_SEED = 28314449
NOISE_FRACTION = .0037
X,W = leggauss(22)


def grid(a,b):
    return a+(b-a)*(1+X)/2,W*(b-a)/2


def gauss(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def double_tag(windows,band,rho,v,c):
    (a,b),(u,vv) = windows
    lo,hi = band
    if rho==1.:
        f,l = max(a,u),min(b,vv)
        if not lo<=0<=hi or f>=l:
            return np.empty((3,0))
        x,w = grid(f,l)
        return np.array([x,x,w*gauss(0.,v)*np.exp(c*x)])
    begin,end = max(lo,u-b),min(hi,vv-a)
    if begin>=end:
        return np.empty((3,0))
    cuts = sorted({begin,end,*[x for x in [u-a,vv-b] if begin<x<end]})
    values = []
    factor = 1/(2*np.pi*v*np.sqrt(1-rho*rho))
    for p,q in zip(cuts[:-1],cuts[1:]):
        d,wd = grid(p,q)
        low,high = np.maximum(2*a+d,2*u-d),np.minimum(2*b+d,2*vv-d)
        s = low[:,None]+(high-low)[:,None]*(1+X)/2
        den = .25*(high-low)[:,None]*W*wd[:,None]*factor*np.exp(c*s/(1+rho))
        values.append(np.array([((s-d[:,None])/2).ravel(),((s+d[:,None])/2).ravel(),den.ravel()]))
    return np.concatenate(values,axis=1)


def evaluate(e,g):
    vf,vl = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*(vf+vl)
    c = np.sqrt(2*e["ratio"])/g
    z = double_tag(e["root_windows"],e["root_difference"],e["correlations"][0],vf,c)
    t = double_tag(e["site_windows"],e["site_difference"],e["correlations"][1],vl,c)
    result = 1.
    for j,field in enumerate(e["settings"]):
        f,l = c*np.asarray(field["fields"])-field["window"]
        mean = vl*l
        dev = np.sqrt(vl)
        def leaf(a,b):
            return np.exp(l*mean/2)*(ndtr((b-mean)/dev)-ndtr((a-mean)/dev)) if a<b else 0.
        def remote(a,b):
            def mass(x):
                return gauss(x,vf)*np.exp(f*x)*leaf(max(a,-x),b)
            edges = [0.,*sorted({-x for x in [a,b] if -32.<x<0.}),32.]
            return sum(quad(mass,p,q,epsabs=2e-12)[0] for p,q in zip(edges[:-1],edges[1:]))
        root = np.exp(-c*z[j,:,None])
        bond = root*np.exp(-c*t[j])
        total = remote(-np.inf,np.inf)+root*leaf(0.,np.inf)+bond
        result = result*bond/total
        probe = e["other"]
        if probe is not None and probe["setting"]==j:
            a,b = probe["band"]
            marked = root*leaf(max(0.,a),b) if probe["region"]=="local" else remote(a,b)
            result = result*marked/total
    return float(z[2]@(result@t[2]))


def predict(experiments,g):
    return np.array([evaluate(e,g) for e in experiments],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.53+.051*(i%14),.51+.052*(i%14)],
                 ratio=.53,inverse_temperature=float(t)) for i,t in enumerate(np.linspace(.082,.338,105))]


def case(**kw):
    e = dict(observable="copy_resonance",ratio=.54,variances=[.82,.95],correlations=[-.59,.73],
             root_windows=[[.18,1.35],[-.14,1.31]],site_windows=[[-.91,.85],[.24,1.47]],
             root_difference=[-.72,.88],site_difference=[.06,.91],other=None,
             settings=[dict(fields=[.67,-.73],window=.37),dict(fields=[-.53,.44],window=-.36)])
    return dict(e,**kw)


def hidden_inputs():
    groups = {"simultaneous_gaussian_slopes":[case(),case(correlations=[.79,-.6])],
              "partial_and_exact_locks":[case(correlations=[1.,.78]),
                                        case(correlations=[-.6,1.],site_difference=[-.1,.83]),
                                        case(correlations=[1.,1.],site_difference=[-.1,.83]),
                                        case(correlations=[1.,1.])],
              "tagged_versus_remote":[case(other=dict(region="local",setting=0,band=[-.73,.64])),
                                 case(other=dict(region="remote",setting=0,band=[-.83,-.19])),
                                 case(other=dict(region="local",setting=1,band=[-.82,-.12]))],
              "warm_calibration":calibration_inputs()[::11]}
    rng = np.random.default_rng(880433)
    for i in range(9):
        def interval():
            return sorted(rng.uniform(-1.56,1.56,2).tolist())
        kw = dict(ratio=float(rng.uniform(.33,.75)),variances=rng.uniform(.51,1.24,2).tolist(),
                  settings=[dict(fields=rng.uniform(-1.03,1.03,2).tolist(),window=float(rng.uniform(-1.03,1.03)))
                            for _ in range(2)])
        partial = rng.uniform(-.62,.83,2).tolist()
        groups["simultaneous_gaussian_slopes"].append(case(**kw,correlations=partial))
        partial[i%2] = 1.
        groups["partial_and_exact_locks"].append(case(**kw,correlations=partial,site_difference=[-.24,.94]))
        groups["tagged_versus_remote"].append(case(**kw,other=dict(region=["local","remote"][i%2],
                                                                    setting=(i//2)%2,band=interval())))
    return groups


def checks():
    e = case(other=dict(region="remote",setting=0,band=[-.87,-.19]))
    other = dict(e["other"],setting=1)
    reflected = dict(e,other=other,root_windows=e["root_windows"][::-1],site_windows=e["site_windows"][::-1],
                     root_difference=[-x for x in e["root_difference"][::-1]],
                     site_difference=[-x for x in e["site_difference"][::-1]],settings=e["settings"][::-1])
    f,r = predict([e,reflected],TRUE_PARAMETER)
    assert np.isclose(f,r,rtol=1e-10)
    bad = predict([case(correlations=[1.,1.])],TRUE_PARAMETER)[0]
    assert bad==0.
    z = .44
    t = .83
    rho = -.49
    v = .86
    c = np.sqrt(2*e["ratio"])/TRUE_PARAMETER
    base,target = np.array([-c*v,-c*v]),np.array([z,t])
    precision = np.array([[1.,-rho],[-rho,1.]])/(v*(1-rho*rho))
    N = 100000
    ratio = np.exp(-base@precision@target-target@precision@target/(2*N))
    assert np.isclose(ratio,np.exp(c*(z+t)/(1+rho)),rtol=.0001)
    return dict(copy_exchange=[f,r],exact_lock_outside_gate=bad,finite_density_ratio=ratio)
