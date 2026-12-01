from math import exp, inf, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

PARAMETER='gain'
TRUE_PARAMETER=1.091
CALIBRATION_SEED=30193607
NOISE_FRACTION=.0037


def setting(b=.67,read='any'):
    return dict(standard=b,read=read)


def record(a=None,b=None,**kw):
    defaults=dict(observable='null_record',scale=.81,detector_load=.79,reference=1.62,powers=[2,1],
                  relation='same_random',total_band=None,fraction_band=None,normalization='conditional')
    return dict(settings=[a or setting(),b or setting(1.04)],**{**defaults,**kw})


def calibration_inputs():
    return [dict(observable='reference_drop',drive=round(.27+1.38*(i+.24)/51,12)) for i in range(51)]


def hidden_inputs():
    coincident,finite,tail=[],[],[]
    for i in range(15):
        r=.41+.47*i
        a=setting(.28+.077*i,('any','random','any','standard','random')[i%5])
        b=setting(1.43-.073*i,('random','any','random','any','any')[i%5])
        rel=('same_random','same_random','different_random','any','same_random')[i%5]
        mark=(None,[.51,1.],[.23,.73])[i%3] if rel=='same_random' else None
        coincident.append(record(a,b,scale=.52+.057*i,detector_load=.37+.073*i,reference=r,
                                 powers=[2,1] if i%2 else [4,2],relation=rel,fraction_band=mark,
                                 normalization=('coefficient','conditional','conditional')[i%3]))
        band=(None,[r,r+1.98],[.24,r],[r-.31,r+1.17],[r+.21,r+4.15])[i%5]
        if band is not None and band[1]-band[0]<.28:
            band=[r,r+1.98]
        finite.append(record(a,b,scale=1.34-.059*i,detector_load=1.33-.067*i,reference=r,
                             powers=([4,1],[3,1],[2,1],[4,2],[1,2])[i%5],relation=rel,
                             total_band=band,fraction_band=mark,normalization=('conditional','coefficient')[i%2]))
        if i<11:
            b=setting(.39+.089*i,'any')
            a=setting(1.42-.108*i,'any')
            rel=('same_random','different_random','any')[i%3]
            tail.append(record(a,b,scale=.59+.072*i,detector_load=.59+.071*i,reference=.58+.39*i,
                               powers=([2,2],[3,2],[1,1],[4,2])[i%4],relation=rel,
                               fraction_band=[.27,.83] if i%2 and rel=='same_random' else None,
                               normalization=('coefficient','conditional')[i%2]))
    upper_edge=[]
    for j,power in enumerate(([3,1],[2,1],[4,1],[4,2],[2,2],[4,2],[2,1],[4,1])):
        upper=1. if j in (3,6) else 1.-10.**(-5-j)
        upper_edge.append(record(setting(.46+.084*j),setting(1.22-.087*j,'random'),scale=.92+.032*j,
                                 detector_load=.68+.058*j,reference=1.43+.26*j,powers=power,
                                 fraction_band=[.2+.051*j,upper],
                                 normalization=('conditional','coefficient')[j%2]))
    return dict(equal_tangent_and_large_resistance_orders=coincident,finite_reference_at_band_edges=finite,
                dominating_tail_identity_and_intersections=tail,near_unit_share_and_exact_tail_atom=upper_edge)


def _moment(s,h,band):
    a,b=band or (0.,1.)
    if s==inf:
        return float(b==1.)
    t=sqrt(pi/s)*h/2
    low=t/sqrt(1-a)
    endpoint=sqrt(t*t+144.)
    high=min(endpoint,t/sqrt(1-b)) if b<1. else endpoint
    if high<=low:
        return 0.
    a,b=sqrt(max(0.,low-t)),sqrt(high-t)
    def kernel(x):
        y=x*x
        return 2*y*sqrt(2*t+y)/(t+y)*exp(-y*(2*t+y))
    points=[v*sqrt(t) for v in (.5,1.,2.,4.,8.,16.) if a<v*sqrt(t)<b]
    return 2/sqrt(pi)*quad(kernel,a,b,points=points,epsabs=2e-11)[0]


def _mark(e,s,scale):
    a,b=e['settings']
    w=[q['standard']/(q['standard']+s) for q in (a,b)]
    if e['relation']=='any':
        return np.prod([1. if q['read']=='any' else (z if q['read']=='standard' else 1-z)
                        for q,z in zip((a,b),w,strict=True)])
    if 'standard' in [a['read'],b['read']]:
        return 0.
    hit=_moment(s,scale,e['fraction_band'])
    return (1-w[0])*(1-w[1])*(hit if e['relation']=='same_random' else 1-hit)


def _coordinate(e):
    a,r=e['detector_load'],e['reference']
    p,q=e['powers']
    T=a+r
    C=(a/T)**p/T**q
    return a,r,p,q,T,C


def _answer(e,g):
    if e['observable']=='reference_drop':
        return g*e['drive']
    a,r,p,q,T,C=_coordinate(e)
    s=g*e['scale']
    c=s*sqrt(pi)
    bare=score=0.
    if 2*q<=p:
        multiplier=2*T/np.power(C,1/p)
        f=c/(2*sqrt(pi*r**3))*exp(-c*c/(4*r))
        weight=f*multiplier
        bare+=weight
        lo,hi=e['total_band'] or (0.,inf)
        if lo<=r<=hi:
            score+=weight*(.5 if r==lo or r==hi else 1.)*_mark(e,r,s)
    if p<=2*q:
        tail=s/(sqrt(T)*C**(1/(2*q)))
        bare+=tail
        if e['total_band'] is None:
            score+=tail*_mark(e,inf,s)
    return float(score/bare if e['normalization']=='conditional' else score)


def _exact(e,g,eps):
    a,r,p,q,T,C=_coordinate(e)
    h=g*e['scale']
    stop=q/(p+q)
    f=lambda u:C*abs(1-u)**p*u**q-eps
    arg=dict(xtol=4e-19,rtol=1e-15)
    u0=brentq(f,0.,stop,**arg)
    u1=brentq(f,stop,1.,**arg)
    u2=brentq(f,1.,T/a,**arg)
    intervals=((T/u2-a,T/u1-a),(T/u0-a,inf))
    z=lambda s:sqrt(pi/s)*h/2
    lo,hi=e['total_band'] or (0.,inf)
    def integrate(s0,s1,marked):
        if marked and e['total_band'] is not None:
            s0,s1=max(lo,s0),min(hi,s1)
        if s1<=s0:
            return 0.
        def read(u):
            s=pi*(h/(2*u))**2
            return exp(-u*u)*(_mark(e,s,h) if marked else 1.)
        return 2/sqrt(pi)*quad(read,z(s1),z(s0),epsabs=5e-14)[0]
    numerator=sum(integrate(x,y,True) for x,y in intervals)
    if e['normalization']=='conditional':
        return numerator/sum(integrate(x,y,False) for x,y in intervals)
    return numerator/eps**min(1/p,1/(2*q))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=record(reference=1.57,relation='same_random',normalization='conditional')
    actual=[_exact(e,g,eps) for eps in (2e-5,2e-7,2e-9)]
    lim=_answer(e,g)
    assert abs(actual[-1]/lim-1)<.001,(actual,lim)
    e.update(total_band=[1.57,4.09],fraction_band=[.25,.8],normalization='coefficient')
    cut=_answer(e,g)
    edge=[_exact(e,g,eps) for eps in (2e-5,2e-7,2e-9)]
    assert abs(edge[-1]/cut-1)<.003,(edge,cut)
    test=record(setting(.46),setting(1.22,'random'),scale=.92,reference=1.43,detector_load=.68,powers=[3,1],
                fraction_band=[.2,.99999999])
    endpoint_record=_answer(test,1.187)
    test['fraction_band']=[.2,1.]
    assert abs(endpoint_record-.1113802654013)<2e-11 and abs(_answer(test,1.187)-endpoint_record)<2e-12
    return dict(finite_joint_origin_records=actual,tangent_and_tail_limit=lim,finite_one_sided_band_records=edge,
                one_sided_band_limit=cut,near_unit_finite_tangent=endpoint_record)
