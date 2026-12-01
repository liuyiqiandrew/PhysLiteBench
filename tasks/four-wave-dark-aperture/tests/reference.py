from itertools import product
from math import asin, atan2, cos, log, pi, sin, sqrt

import numpy as np
from scipy.integrate import quad

PARAMETER='gain'
TRUE_PARAMETER=1.092
CALIBRATION_SEED=29712629
NOISE_FRACTION=.0037


def probe(f,s=None,p=0.,c=.9):
    return dict(first=f,second=s,phase=p,contrast=c)


def record(a=(2,2,2,2),p=(),detune=0.,rate=.72,normalization='coefficient'):
    return dict(observable='dark_record',amplitudes=list(a),probes=list(p),detune=detune,rate=rate,
                normalization=normalization)


def calibration_inputs():
    return [dict(observable='isolated_intensity',drive=round(.31+1.39*(i+.29)/49,12)) for i in range(49)]


def hidden_inputs():
    overlapping,singular,touching=[],[],[]
    patterns=[(2,3,2,4),(5,1,3,3),(3,6,2,3),(2,7,2,4),(4,1,2,4),(2,5,3,3),(1,6,2,5)]
    ranks=[(2,2,2,2),(4,1,1,4),(4,2,3,3),(2,2,3,3),(4,1,5,2),(3,6,4,5),(1,1,1,1),(7,4,4,7)]
    tangencies=[(2,2,5,1),(5,1,2,2),(3,2,7,2),(5,2,8,1),(4,1,6,1),(7,1,4,2),(1,4,1,6)]
    for i in range(12):
        p=[probe(i%4,((i+1)%4),-.81+.155*i,.61+.02*i),
           probe((i+2)%4,None,.84-.15*i,.79-.013*i)]
        overlapping.append(record(patterns[i%len(patterns)],p,.51+.072*i,(.47,1.,1.37)[i%3],
                                  ('conditional','coefficient')[i%2]))
        p=[probe(i%4,(i+1)%4,.18-.037*i,.9),probe((i+2)%4,(i+3)%4,-.16+.053*i,.89)]
        if i%4==0:
            p.append(probe((i+1)%4,None,.47,.64))
        singular.append(record(ranks[i%len(ranks)],p,0. if i%4==0 else .47+.077*i,
                               (.48,.63,1.,1.39)[i%4],('coefficient','conditional','coefficient')[i%3]))
    for i in range(15):
        p=[probe(i%4,None,-.56+.075*i,.89),probe((i+2)%4,(i+1)%4,.67-.083*i,.76)]
        if i%3==1:
            p.append(probe((i+3)%4,None,.6-.07*i,.81))
        touching.append(record(tangencies[i%len(tangencies)],p,.51+.061*i,(.49,1.,1.38,.66)[i%4],
                               ('conditional','coefficient')[i%2]))
    return dict(regular_annular_overlap=overlapping,simultaneous_logarithmic_radii=singular,
                direction_selected_contact_of_annuli=touching)


def _limits(a,b):
    return abs(a-b),a+b,4*a*b


def _internal(a,b,r):
    if r==0:
        return pi/2,pi/2
    q=(r*r+a*a-b*b)/(2*r)
    return np.arccos(np.clip(q/a,-1,1)),np.arccos(np.clip((r-q)/b,-1,1))


def _spectrum(e,r):
    a,b,c,d=e['amplitudes']
    A,B=_internal(a,b,r)
    C,D=_internal(c,d,r)
    out=np.zeros(7,dtype=complex)
    for s,t in product((-1,1),repeat=2):
        ph=(s*A,-s*B,pi+t*C,pi-t*D)
        poly=np.array([1.+0j])
        for p in e['probes']:
            x=ph[p['first']]-p['phase']
            contrast=p['contrast']
            if p['second'] is None:
                z=np.exp(1j*x)*contrast/4
                poly=np.convolve(poly,[np.conj(z),.5,z])
            else:
                poly*=.5+.5*contrast*cos(x-ph[p['second']])
        start=3-len(poly)//2
        out[start:start+len(poly)]+=poly/4
    return out.real


def _window_moments(h,rate,side):
    if h==0 or rate>1:
        return np.array([0.,0.,0.,.5,0.,0.,0.])
    if rate<1:
        return np.array([(side if k%2 else 1)*sin(k*pi/2)/(pi*k) if k else .5 for k in range(-3,4)])
    def area(t):
        x=np.clip(side*h*cos(t),-1.,1.)
        return .5+(asin(x)+x*sqrt(1-x*x))/pi
    cuts=[pi/2]
    if h>1:
        first=np.arccos(1/h)
        cuts.extend([first,pi-first])
    return np.array([quad(lambda t:cos(k*t)*area(t),0.,pi,points=cuts,epsabs=3e-12)[0]/pi for k in range(-3,4)])


def _answer(e,g):
    if e['observable']=='isolated_intensity':
        return (g*e['drive'])**2
    a,b,c,d=e['amplitudes']
    l,h,M=_limits(a,b)
    L,H,P=_limits(c,d)
    B=sqrt(M*P)
    if max(l,L)==min(h,H):
        r=max(l,L)
        side=-1 if h==r else 1
        moments=_window_moments(e['detune'],e['rate'],side)
        yes=float(moments @ _spectrum(e,r))/(pi*B)
        no=.5/(pi*B)
    elif any((l==L,h==H)):
        common=[(l,2 if l==0 else 1)] if l==L else []
        if h==H:
            common.append((h,1))
        divisor=pi*pi*B
        rate=min(1.,e['rate']) if e['detune'] else 1.
        yes=rate*sum(w*_spectrum(e,r)[3] for r,w in common)/divisor
        no=rate*sum(w for _,w in common)/divisor
    else:
        left=max(l,L)**2
        right=min(h,H)**2
        def integrand(t,marked):
            x=left+(right-left)*sin(t)**2
            selection=_spectrum(e,sqrt(x))[3] if marked else 1.
            return 2*selection/(pi*pi*sqrt((x-min(l,L)**2)*(max(h,H)**2-x)))
        yes,no=[quad(integrand,0,pi/2,args=(marked,),epsabs=2e-10)[0] for marked in (True,False)]
    return float(yes/no if e['normalization']=='conditional' else yes/g**2)


def _finite_bare(e,g,epsilon):
    ap=epsilon/g
    a,b,c,d=e['amplitudes']
    l,h,M=_limits(a,b)
    L,H,P=_limits(c,d)
    def radius(t,low,span):
        return sqrt(low**2+span*sin(t/2)**2)
    def coord(r,low,high):
        r=max(low,min(high,r))
        return 2*atan2(sqrt((r-low)*(r+low)),sqrt((high-r)*(high+r)))
    def second(t):
        r=radius(t,l,M)
        if r==0:
            return (coord(ap,L,H)-coord(0.,L,H))/pi
        lo,hi=max(L,r-ap),min(H,r+ap)
        if hi<=lo:
            return 0.
        u,v=coord(lo,L,H),coord(hi,L,H)
        low_u=coord(ap-r,L,H)
        def window(u):
            p=radius(u,L,P)
            if r+p<=ap:
                return 1.
            delta=abs(r-p)
            if delta>=ap or p==0:
                return 0.
            chord=sqrt((ap-delta)*(ap+delta)/(4*r*p))
            return 2*asin(min(1.,chord))/pi
        bends=[low_u] if u<low_u<v else []
        return quad(window,u,v,points=bends,epsabs=1e-20,epsrel=2e-5)[0]/pi
    lo,hi=max(l,L-ap),min(h,H+ap)
    if hi<=lo:
        return 0.
    cuts=[lo,hi,L+ap,H-ap,ap-L,ap-H]
    for s in (l,h,L,H):
        for d in np.geomspace(ap,1.,11):
            cuts.extend((s-d,s+d))
    breaks=sorted(set(coord(r,l,h) for r in cuts if lo<r<hi))
    return quad(second,coord(lo,l,h),coord(hi,l,h),points=breaks,epsabs=1e-20,
                epsrel=6e-5,limit=200)[0]/pi


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    power=record((1,1,1,1))
    exact=_answer(power,g)
    sizes=(.002,.0002,.00002)
    finite=[_finite_bare(power,g,e)/(e*e) for e in sizes]
    slope=(finite[-1]-finite[0])/log(sizes[0]/sizes[-1])
    assert abs(slope/exact-1)<.004,(finite,slope,exact)
    tangent=record((2,2,5,1))
    coef=_answer(tangent,g)
    shapes=[_finite_bare(tangent,g,e)/(e*e) for e in (.12,.028,.0065)]
    assert abs(shapes[-1]/coef-1)<.003,(shapes,coef)
    pinned=record((2,2,5,1),[probe(0,None,0.,.8)],1.13,.6,'conditional')
    angle=_answer(pinned,g)
    assert abs(angle-(.5-.8/pi))<2e-12,angle
    regular=record((3,2,4,2))
    regular_ref=_answer(regular,g)
    regular_finite=_finite_bare(regular,g,.012)/.012**2
    assert abs(regular_finite/regular_ref-1)<.003,(regular_finite,regular_ref)
    return dict(logarithmic_density_samples=finite,logarithmic_secant=slope,logarithmic_coefficient=exact,
                tangency_finite_coefficients=shapes,tangency_coefficient=coef,directional_read=angle,
                regular_finite_coefficient=regular_finite,regular_coefficient=regular_ref)
