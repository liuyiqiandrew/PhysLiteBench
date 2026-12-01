from math import asin, erf, erfc, exp, log, pi, sin, cos, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import beta, erfcx

PARAMETER='gain'
TRUE_PARAMETER=1.104
CALIBRATION_SEED=30620923
NOISE_FRACTION=.0037


def setting(w=(.69,1.14),r=-1):
    return dict(drives=list(w),read=r)


def record(a=None,b=None,**kw):
    d=dict(observable='signal_record',scales=[.85,1.17],heights=[.89,.89],loads=[.59,1.38],power=2,
           total_bands=[None,None],relation='same',normalization='conditional')
    return dict(settings=[a or setting(),b or setting((1.23,.74))],**{**d,**kw})


def calibration_inputs():
    return [dict(observable='reference_conductance',drive=round(.27+1.43*(i+.19)/51,12)) for i in range(51)]


def hidden_inputs():
    both,bands,tail=[],[],[]
    for i in range(14):
        s=[.53+.062*i,1.36-.059*i]
        b=[.44+.119*i,2.1-.104*i]
        q=.49+.066*i
        a=setting((.37+.074*i,1.45-.077*i),(-1,-1,0,1)[i%4])
        c=setting((1.42-.075*i,.4+.078*i),(-1,0,0,1)[i%4])
        both.append(record(a,c,scales=s,loads=b,heights=[q,q],relation=('same','different','same')[i%3],
                           normalization=('conditional','conditional','coefficient')[i%3]))
        data=[([b[0],b[0]+1.72],None),
              (None,[.23,b[1]]),
              ([.3,b[0]+1.28],[b[1],b[1]+1.06]),
              (None,None),
              ([b[0]+.35,b[0]+2.11],None)]
        bands.append(record(a,c,scales=s[::-1],loads=b,heights=[q,q if i%3 else q+.021],total_bands=list(data[i%5]),
                            relation=('any','same','different')[i%3],normalization=('coefficient','conditional')[i%2]))
        if i<11:
            tail.append(record(a,c,scales=s,loads=b,heights=[.59+.07*i,1.39-.071*i],power=3,
                               total_bands=[None,None] if i%5!=4 else [[.49,3.14],None],
                               relation=('any','same','different')[i%3],normalization=('coefficient','conditional')[i%2]))
    return dict(two_logarithmic_sectors_when_maxima_match=both,turning_points_at_original_band_edges=bands,
                cubic_tail_ratio_and_bank_occupancy=tail)


def _tail_density(a,z):
    return a/(2*z**1.5)*exp(-pi*a*a/(4*z)) if z>0 else 0.


def _draw(e,u,v,h):
    w=np.array([u,v])
    p=[]
    for r in e['settings']:
        z=w*np.array(r['drives'])
        q=(z/z.sum())*(r['read'] in (-1,0),r['read'] in (-1,1))
        p.append(q)
    a,b=p
    hit=np.sum(a*b*h)
    joint=a.sum()*b.sum()
    return dict(same=hit,different=joint-hit,any=joint)[e['relation']]


def _parameters(e,g):
    A=g*np.array(e['scales'])
    X=np.array(e['heights'])
    B=np.array(e['loads'])
    p=e['power']
    C=(p**p/(p-1)**(p-1))*X
    return A,X,B,C


def _answer(e,g):
    if e['observable']=='reference_conductance':
        return g*e['drive']
    A,X,B,C=_parameters(e,g)
    p=e['power']
    F=C*B**(p-1)
    a=.5/(p-1)
    D=A*a*F**(-a)
    allowed=all(v is None for v in e['total_bands'])
    if p==3:
        tail=np.prod(D)*beta(a,1-2*a)/a
        root=np.sqrt(F)
        def marked(z):
            return .5*(_draw(e,root[0],root[1]*sqrt(z),1.)+_draw(e,root[0]*sqrt(z),root[1],1.))
        mark=quad(marked,0.,1.,weight='alg',wvar=(a-1,-2*a),epsabs=2e-11,limit=110)[0]/beta(a,1-2*a) if allowed else 0.
        return float(mark if e['normalization']=='conditional' else tail*mark)
    norm=2*np.prod(D)
    signal=norm*_draw(e,*F,1.) if allowed else 0.
    if X[0]==X[1]:
        Q=[_tail_density(u,x) for u,x in zip(A,B,strict=True)]
        density=8*np.prod(B*Q)/X[0]
        norm+=density
        factor=1.
        for x,v in zip(B,e['total_bands'],strict=True):
            if v is not None:
                if x==v[0] or x==v[1]:
                    factor*=.5
                elif not v[0]<x<v[1]:
                    factor=0.
        w=np.sqrt(pi/B)*A/2
        H=1-np.sqrt(pi)*w*erfcx(w)
        signal+=density*factor*_draw(e,*B,H)
    return float(signal/norm if e['normalization']=='conditional' else signal)


def _invert(r,h,b,C,p):
    if p==2:
        u=(r/h)/(1+sqrt(max(0.,1-r/h)))**2
        return b*u,b/u if u else np.inf
    z=r/C
    args=dict(xtol=2e-22,rtol=1e-15)
    u=brentq(lambda q:q*(1-q)**2-z,0.,1/3,**args)
    v=brentq(lambda q:(1-q)*q*q-z,0.,2/3,**args)
    return b*u/(1-u),b*(1-v)/v if v else np.inf


def _finite(e,g,eps):
    A,H,B,C=_parameters(e,g)
    p=e['power']
    hp=pi/2
    def cdf(r):
        if r>=H[1]:
            return 1.
        if r<=0:
            return 0.
        low,high=_invert(r,H[1],B[1],C[1],p)
        tail=erf(A[1]*sqrt(pi/high)/2)
        return tail+(erfc(A[1]*sqrt(pi/low)/2) if low>0 else 0.)
    def law(t):
        r=min(H[0]*sin(t)**4,np.nextafter(H[0],0.))
        if r<=0:
            return 0.
        l,u=_invert(r,H[0],B[0],C[0],p)
        den=C[0]*B[0]**(p-1)
        base=sum(_tail_density(A[0],x)*(x+B[0])**(p+1)/(den*abs(B[0]-(p-1)*x)) for x in (l,u) if x>0)
        return 4*H[0]*sin(t)**3*cos(t)*base*(cdf(r+eps)-cdf(r-eps))
    cuts=[.2,.4,.7,1.,1.25,1.43]
    for x in (eps,H[1]-eps,H[1]+eps,H[0]-eps):
        if 0<x<H[0]:
            cuts.append(asin((x/H[0])**.25))
    cuts.extend(x for x in np.geomspace(eps**.25/5,.07,12) if 0<x<hp)
    cuts.extend(hp-x for x in np.geomspace(sqrt(eps)/5,.07,14) if 0<x<hp)
    return quad(law,0.,hp,points=sorted(set(cuts)),epsabs=3e-16,epsrel=8e-6,limit=320)[0]


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=record(relation='any',normalization='coefficient')
    q=(2e-5,2e-7,2e-9)
    vals=[_finite(e,g,x)/x for x in q]
    mark=_answer(e,g)
    slope=(vals[-1]-vals[-2])/log(q[-2]/q[-1])
    assert abs(slope/mark-1)<.012,(vals,slope,mark)
    e.update(power=3)
    bare=_answer(e,g)
    true=[_finite(e,g,x)/sqrt(x) for x in q]
    assert abs(true[-1]/bare-1)<.005,(true,bare)
    return dict(finite_quadratic_matches_over_epsilon=vals,quadratic_log_secant=slope,quadratic_limit=mark,
                finite_cubic_matches_over_sqrt_epsilon=true,cubic_limit=bare)
