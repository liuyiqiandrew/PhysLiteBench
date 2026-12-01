import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER = "gain"
TRUE_PARAMETER = 1.07
CALIBRATION_SEED = 28314650
NOISE_FRACTION = .0037
X,W = leggauss(27)


def gauss(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def mesh(a,b):
    return a+(b-a)*(1+X)/2,(b-a)*W/2


def evaluate(e,g):
    v = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*sum(v)
    c = np.sqrt(2*e["ratio"])/g
    p = e["point_fraction"]
    x1,x2 = e["root_window"]
    y1,y2 = e["line_window"]
    t1,t2 = x1+y1,x2+y2
    mid = sorted([t1,x1+y2,x2+y1,t2])
    a,b = e["mark_band"]
    special = p if a<=0<=b else 0.
    lo = max(0.,a)
    bulk_marker = quad(lambda m: gauss(m,v[0])*gauss(-m,v[1]),lo,b,epsabs=1e-13)[0] if b>lo else 0.
    if e["observable"]=="available":
        intensity = special*gauss(0.,v[0])*gauss(0.,v[1])+.5*(1-p)*bulk_marker
        return intensity*np.exp(c*t1)*np.expm1(c*(x2-x1))*np.expm1(c*(y2-y1))/(c*c)
    parts = []
    tag = e["other"]
    marked = tag is not None
    for j,s in enumerate(e["settings"]):
        f,l = h = c*np.array(s["fields"])-s["window"]
        m = h*v
        sigma = np.sqrt(v[1])
        vt,mt = sum(v),sum(m)
        cond = np.sqrt(v[0]*v[1]/vt)
        t = c*s["mark_field"]
        factor = p+(1-p)*np.sinh(t)/t if t else 1.
        def mass(a,b,local):
            if local:
                lo = max(0.,a)
                return np.exp(l*m[1]/2)*(ndtr((b-m[1])/sigma)-ndtr((lo-m[1])/sigma)) if b>lo else 0.
            def integrand(z):
                mean = m[1]+v[1]/vt*(z-mt)
                high = min(b,z)
                return gauss(z-mt,vt)*(ndtr((high-mean)/cond)-ndtr((a-mean)/cond)) if high>a else 0.
            begin,end = max(0.,a,mt-13*np.sqrt(vt)),mt+13*np.sqrt(vt)
            if end<=begin:
                return 0.
            return np.exp(h@m/2)*quad(integrand,begin,end,points=[b] if begin<b<end else None,
                                       epsabs=2e-12)[0]
        ordinary,near = factor*mass(-np.inf,np.inf,False),mass(0.,np.inf,True)
        if marked and tag["setting"]==j:
            local = tag["region"]=="local"
            mweight = mass(*tag["band"],local)*(1. if local else factor)
        else:
            local,mweight = False,None
        parts.append((t+f-l,ordinary,near,local,mweight))
    def event(d,m,root=None):
        W = 1.
        for (disc,bulk,cloud,local,probe) in parts:
            atom = np.exp(-c*d+disc*m)
            D = bulk+atom+(root*cloud if root is not None else 0.)
            W = W*atom/D
            if probe is not None:
                if local and root is None:
                    return 0.*atom
                W = W*probe*(root if local else 1.)/D
        return W*np.exp(c*d)
    total = 0.
    if special:
        r,wr = mesh(x1,x2)
        t,wt = mesh(y1,y2)
        D = r[:,None]+t
        weights = event(D,0.,np.exp(-c*r)[:,None])
        total = special*gauss(0.,v[0])*gauss(0.,v[1])*(wr@(weights@wt))
    if p<1. and b>lo:
        marks,wm = mesh(lo,b)
        norms = wm*gauss(marks,v[0])*gauss(-marks,v[1])
        for l,r in zip(mid[:-1],mid[1:]):
            a,wa = mesh(l,r)
            area = np.minimum(x2,a-y1)-np.maximum(x1,a-y2)
            total += .5*(1-p)*((wa*area)@(event(a[:,None],marks)@norms))
    return float(total)


def predict(experiments,g):
    return np.array([evaluate(e,g) for e in experiments],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.51+.055*(i%13),.53+.053*(i%14)],ratio=.52,
                 inverse_temperature=float(t)) for i,t in enumerate(np.linspace(.081,.339,105))]


def case(**updates):
    e = dict(observable="marked_return",variances=[.73,1.05],ratio=.56,point_fraction=.37,
             mark_band=[-1.,1.],root_window=[-1.13,.78],line_window=[-.87,.91],other=None,
             settings=[dict(fields=[-.58,.56],window=.4,mark_field=-.71),
                       dict(fields=[.57,-.52],window=-.36,mark_field=.74)])
    return dict(e,**updates)


def count(e):
    out = dict(e,observable="available")
    del out["other"],out["settings"]
    return out


def hidden_inputs():
    e = case()
    groups = {"quenched_candidate_count":[count(e),count(case(mark_band=[-.92,-.14])),
                                         count(case(mark_band=[0.,.6],point_fraction=1.)),
                                         count(case(mark_band=[.02,.59],point_fraction=1.))],
              "anchored_returns":[e,case(point_fraction=0.),case(mark_band=[-.93,-.21]),
                                   case(mark_band=[.07,.96]),case(mark_band=[-.82,0.])],
              "cloud_survival":[case(other=dict(setting=0,region="local",band=[-.82,.94])),
                                case(point_fraction=0.,other=dict(setting=0,region="local",band=[-.82,.94])),
                                case(other=dict(setting=1,region="remote",band=[-.92,-.18]))],
              "warm_calibration":calibration_inputs()[::11]}
    rng = np.random.default_rng(541127)
    for j in range(7):
        cfg = dict(variances=rng.uniform(.5,1.22,2).tolist(),ratio=float(rng.uniform(.33,.74)),
                   point_fraction=float(rng.uniform(.02,.89)),mark_band=[-.96+.11*j,.57+.059*j],
                   settings=[dict(fields=rng.uniform(-1.,1.,2).tolist(),window=float(rng.uniform(-1.,1.)),
                                  mark_field=float(rng.uniform(-1.,1.))) for _ in range(2)])
        groups["quenched_candidate_count"].append(count(case(**cfg)))
        groups["anchored_returns"].append(case(**cfg))
        groups["cloud_survival"].append(case(**cfg,other=dict(setting=j%2,region=["local","remote"][(j//2)%2],
                                                              band=[-.79,.48+.149*j])))
    return groups


def checks():
    e = case(point_fraction=0.)
    a,b,full = predict([count(dict(e,mark_band=[-1.,0.])),count(dict(e,mark_band=[0.,1.])),count(e)],TRUE_PARAMETER)
    assert a==0.<b and full==b
    m = case(point_fraction=1.)
    disjoint,touch = predict([count(dict(m,mark_band=[.001,1.])),count(dict(m,mark_band=[0.,1.]))],TRUE_PARAMETER)
    assert disjoint==0.<touch
    return dict(negative_and_positive_count=[a,b,full],closed_zero_edge=[disjoint,touch])
