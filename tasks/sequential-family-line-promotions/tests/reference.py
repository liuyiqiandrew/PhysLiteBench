import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp,ndtr

PARAMETER="gain"
TRUE_PARAMETER=1.086
CALIBRATION_SEED=28315367
NOISE_FRACTION=.0037


def shape(e):
    a,b=e["root_window"]
    u,v=e["site_window"]
    xmin,xmax=max(0.,a),min(b,e["family_boost"])
    ymin,ymax=max(0.,u),v
    cap=e["site_boost"]
    if xmax<=xmin or ymax<=ymin:
        return 0.
    events=[p for p in [cap-ymax,cap-ymin] if xmin<p<xmax]
    return quad(lambda x:max(0.,min(ymax,cap-x)-ymin),xmin,xmax,
                points=events,epsabs=1e-13)[0]


def evaluate(e,g):
    V=np.asarray(e["variances"])*g*g
    if e["observable"]=="warm_energy":
        return -V.sum()*e["inverse_temperature"]
    area=shape(e)
    if not area:
        return 0.
    c=np.sqrt(2*e["ratio"])/g
    a,b=e["settings"][:2]
    shifts=(c*np.asarray(a["fields"])-a["detune"])*V
    S=V.sum()
    eta=V[0]/S
    var=V[1]*eta
    m=shifts.sum()
    def total(t):
        return np.exp(-(t-m)**2/(2*S))*ndtr((shifts[0]+eta*(t-m))/np.sqrt(var))
    normal=quad(total,0,np.inf,epsabs=1e-11)[0]
    normal*=np.exp(.5*np.sum(shifts*shifts/V))/np.sqrt(2*np.pi*S)
    p=c*b["fields"][1]-b["detune"]
    leaf=quad(lambda y:np.exp(p*y-y*y/(2*V[1])),0,np.inf,epsabs=1e-11)[0]
    first=quad(lambda y:np.exp(shifts[1]*y/V[1]-y*y/(2*V[1])),*e["first_band"],epsabs=1e-11)[0]
    return float(area*first/(normal*leaf)/(2*np.pi*np.sqrt(V.prod())*c*c))


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.499+.027*(i%27),1.221-.029*(i%25)],
        ratio=.324+.013*(i%31),inverse_temperature=float(x))
        for i,x in enumerate(np.linspace(.081,.338,105))]


def setting(f,d):
    return dict(fields=f,detune=d)


def case(**kwargs):
    e=dict(observable="promotion_record",variances=[.72,1.01],ratio=.63,
        settings=[setting([.68,-.43],.22),setting([-.36,.66],-.31),setting([.62,.14],.07)],
        family_boost=.63,site_boost=.48,first_band=[.113,1.43],
        root_window=[-.13,.73],site_window=[-.21,.84])
    return dict(e,**kwargs)


def hidden_inputs():
    e=case()
    out=dict(sequential_work_budget=[e,case(root_window=[.31,.72],site_window=[.19,.84]),
         case(root_window=[.12,.42],site_window=[.21,.72]),case(root_window=[-.34,0.]),
         case(site_window=[-.32,0.]),case(site_boost=0.),case(family_boost=0.),
         case(family_boost=.32,site_boost=.73),case(root_window=[.61,.79],family_boost=.78,site_boost=.62)],
        thermal_aperture_amplitude=[case(first_band=[.11,.46]),case(first_band=[.61,1.47]),
        case(settings=e["settings"][:2]+[setting([-.91,.84],-.91)]),
        case(settings=[setting([-.89,.83],-.69),setting([.74,-1.01],.41),e["settings"][2]])],
        warm_calibration=calibration_inputs()[::13])
    rng=np.random.default_rng(643597)
    for i in range(9):
        fs=[setting(rng.uniform(-1.04,1.04,2).tolist(),float(rng.uniform(-1.03,1.03))) for j in range(3)]
        q=case(variances=rng.uniform(.50,1.23,2).tolist(),ratio=float(rng.uniform(.33,.74)),settings=fs,
             family_boost=.25+.064*i,site_boost=.34+.045*i,
             root_window=[-.25+.055*i,.57+.026*i],site_window=[.03+.033*i,.65+.034*i])
        out["sequential_work_budget"].append(q)
        out["thermal_aperture_amplitude"].append(dict(q,first_band=[.059+.074*i,1.49-.045*i]))
    return out


def smoothed_area(e,Nlog):
    gamma,eta=e["family_boost"],e["site_boost"]
    lo,hi=e["root_window"]
    u,v=e["site_window"]
    q0,q1,q2=.79,.55,1.12
    A0,A1,A2=.71,.86,.68
    def averaged(t):
        def integrand(z):
            x,y=Nlog*t,Nlog*z
            f=-x
            w=-x-y
            stage1=Nlog*gamma
            stage2=Nlog*eta
            d0=logsumexp([np.log(q0),np.log(A0)+f,w])
            d1=logsumexp([np.log(q1),np.log(A1)+f+stage1,w+stage1])
            d2=logsumexp([np.log(q2),np.log(A2)+f,w+stage2])
            return q0*A1*np.exp(x+y+f+w+stage1+w+stage2-d0-d1-d2)
        points=sorted({z for z in (0.,-t,eta-t) if u<z<v})
        return quad(integrand,u,v,points=points,epsabs=9e-9,limit=140)[0]
    points=sorted({x for x in (0.,gamma,eta,eta-u,eta-v) if lo<x<hi})
    return quad(averaged,lo,hi,points=points,epsabs=5e-8,limit=100)[0]


def checks():
    e=case()
    a=shape(e)
    known=e["site_boost"]**2/2
    assert abs(a-known)<1e-13
    finite=[smoothed_area(e,v) for v in (28,140,460)]
    assert abs(finite[-1]/a-1)<.023
    assert abs(finite[-1]-a)<abs(finite[0]-a)
    lo,hi=e["root_window"]
    mid=.15
    lhs=evaluate(dict(e,root_window=[lo,mid]),TRUE_PARAMETER)
    rhs=evaluate(dict(e,root_window=[mid,hi]),TRUE_PARAMETER)
    assert abs(lhs+rhs-evaluate(e,TRUE_PARAMETER))<1e-13
    return dict(logarithmic_work_triangle=[a,known],finite_weight_promotions=[finite,a])
