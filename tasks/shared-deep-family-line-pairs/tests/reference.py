from functools import lru_cache
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr,ndtri
from scipy.stats import qmc

PARAMETER="gain"
TRUE_PARAMETER=1.081
CALIBRATION_SEED=28315501
NOISE_FRACTION=.0037
SAMPLES=qmc.Sobol(4,scramble=True,seed=432607).random_base2(15).T
X,W=leggauss(40)


def gaussian(x,V):
    return np.exp(-.5*x*x/V)/np.sqrt(2*np.pi*V)


def intervals(settings,variance):
    normal=[0.,1.]
    for q in settings:
        if q["read"]["region"] in ("lower","higher","any") and q["read"]["band"] is not None:
            for x in q["read"]["band"]:
                if x<0:
                    normal.append(2*ndtr(-x/np.sqrt(variance))-1)
    normal=sorted(set(normal))
    return list(zip(normal[:-1],normal[1:]))


@lru_cache(maxsize=256)
def response(e_json,g):
    e=json.loads(e_json)
    F,L=np.asarray(e["variances"])*g*g
    c=np.sqrt(2*e["ratio"])/g
    a,b=e["line_window"]
    q0,q1=SAMPLES[:2]
    exp=np.exp(c*a)
    B=exp*np.expm1(c*(b-a))
    u=np.array([exp+B*np.minimum(q0,q1),exp+B*np.maximum(q0,q1)])
    total_intensity=B/c
    measure=total_intensity*gaussian(0.,L)
    data=[]
    for s in e["settings"]:
        l,h=s["read"]["band"] or (-np.inf,np.inf)
        regions=s["read"]["region"]
        field=c*np.array(s["fields"])-s["detune"]
        weights=np.exp(c*np.array(s["boosts"]))[:,None]/u
        data.append((l,h,regions,field,weights))
    output=0.
    if e["type"]!="different":
        t=-np.log1p(-SAMPLES[2])
        avg=np.ones_like(t)
        for l,h,read,field,tags in data:
            def f(y):
                return np.exp(field[1]*y-y*y/(2*L))/np.sqrt(2*np.pi*L)
            complete=quad(f,0.,np.inf,epsabs=1e-11)[0]
            q=max(l,0.)
            count=quad(f,q,h,epsabs=1e-11)[0] if h>q and read in ("siblings","any") else 0.
            gate=l<=0<h
            permitted=(read in ("lower","any"))*tags[0]+(read in ("higher","any"))*tags[1]
            avg*=((gate*permitted*measure+t*count)/(tags.sum(axis=0)*measure+t*complete))
        output+=avg.mean()*gaussian(0.,F)*measure/(2*c)
    if e["type"]!="same" and all(d[2]!="siblings" for d in data):
        diff=0.
        cov=F*L/(F+L)
        strips=intervals(e["settings"],cov)
        for a,b in strips:
            for p,q in strips:
                probability=np.array([(b-a)*SAMPLES[2]+a,(q-p)*SAMPLES[3]+p])
                bridge=np.sqrt(cov)*ndtri(np.minimum(.5+probability/2,1-1e-15))
                joint=np.ones_like(SAMPLES[0])
                for l,h,read,field,tags in data:
                    marks=(l<=-bridge)&(-bridge<=h)
                    masks=np.asarray([read in ("lower","any"),read in ("higher","any")])[:,None]
                    t=tags*np.exp((field[0]-field[1])*bridge)
                    joint*=((masks*marks*t).sum(axis=0)/t.sum(axis=0))
                diff+=(b-a)*(q-p)*joint.mean()
        J=.5*gaussian(0.,F+L)*total_intensity
        output+=diff*J*J/2
    return float(output)


def evaluate(e,g):
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*sum(e["variances"])*g*g
    return response(json.dumps(e,sort_keys=True),g)


def predict(inputs,gain):
    return np.array([evaluate(e,gain) for e in inputs],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.493+.028*(i%27),1.223-.031*(i%23)],
                 ratio=.323+.014*(i%31),inverse_temperature=float(t))
            for i,t in enumerate(np.linspace(.081,.337,104))]


def setting(f,d,b,r="any",band=None):
    return dict(fields=f,detune=d,boosts=b,read=dict(region=r,band=band))


def case(**kw):
    e=dict(observable="pair_record",variances=[.72,.94],ratio=.61,line_window=[-.79,.62],
        type="either",settings=[setting([.61,-.44],.24,[.38,-.54],"lower"),
                               setting([-.38,.63],-.31,[.14,.45],"siblings",[.06,1.34])])
    return dict(e,**kw)


def hidden_inputs():
    a,b=case()["settings"]
    U=dict(a,read=dict(region="any",band=None))
    V=dict(b,read=dict(region="any",band=None))
    o=dict(clustered_two_lines=[case(),case(type="same"),case(type="different"),
        case(settings=[U,V],type="same"),case(settings=[U,V],type="different"),
        case(settings=[U,V],type="either"),case(line_window=[-.68,-.33],type="same"),
        case(type="same",settings=[dict(a,read=dict(region="lower",band=[-.6,0.])),b])],
        separate_bridge_lines=[case(settings=[a,dict(b,read=dict(region="higher",band=[-.75,.21]))]),
        case(type="different",settings=[a,dict(b,read=dict(region="higher",band=[-.75,0.]))]),
        case(type="different",settings=[a,dict(b,read=dict(region="higher",band=[0.,.8]))]),
        case(type="different",settings=[
            dict(a,read=dict(region="any",band=[-.91,-.12])),
            dict(b,read=dict(region="higher",band=[-.31,.04]))])],
        warm_holdout=calibration_inputs()[::13])
    rng=np.random.default_rng(643871)
    for i in range(8):
        e=case(variances=rng.uniform(.51,1.21,2).tolist(),ratio=float(rng.uniform(.34,.74)),
               line_window=[-.98+.071*i,.44+.13*i])
        f=[setting(rng.uniform(-1.03,1.03,2).tolist(),float(rng.uniform(-1.02,1.02)),
                  rng.uniform(-1.03,1.03,2).tolist()) for j in range(2)]
        o["clustered_two_lines"].append(dict(e,type=["same","either"][i%2],settings=[
                dict(f[0],read=dict(region="lower",band=None)),
                dict(f[1],read=dict(region="siblings",band=[.09+.09*i,1.44]))]))
        o["separate_bridge_lines"].append(dict(e,type=["different","either"][i%2],settings=[
                dict(f[0],read=dict(region="any",band=[-.91+.071*i,.49])),
                dict(f[1],read=dict(region="higher",band=[-1.32+.066*i,.38-.09*i]))]))
    return o


def checks():
    e=case()
    g=TRUE_PARAMETER
    val=evaluate(e,g)
    split=sum(evaluate(dict(e,type=r),g) for r in ("same","different"))
    assert abs(val-split)<2e-13
    T=[dict(s,read=dict(region="any",band=None)) for s in e["settings"]]
    same=evaluate(dict(e,type="same",settings=T),g)
    F,L=g*g*np.array(e["variances"])
    c=np.sqrt(2*e["ratio"])/g
    a,b=e["line_window"]
    x=(a+b)/2+(b-a)*X/2
    w=(b-a)/2*W*np.exp(c*x)
    h=w.sum()*gaussian(0.,L)
    formula=gaussian(0.,F)*h/(2*c)
    assert abs(same/formula-1)<2e-12
    def finite(n):
        f=np.sqrt(n)
        offset=np.log(n)/(2*c)
        def part(r):
            t=-offset-np.log(r)/c
            mu=r*(w@gaussian((x-t)/f,L))
            return gaussian(t/f,F)*np.exp(-mu)*(mu/r)**2/(2*c)
        return quad(part,0.,np.inf,epsabs=1e-10)[0]
    values=[finite(n) for n in (128,1024,16384)]
    assert abs(values[-1]/formula-1)<.012
    return dict(two_route_partition=[val,split],finite_cluster_intensity=[values,formula])
