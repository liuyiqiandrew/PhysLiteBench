from math import erf, exp, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_laguerre, roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.119
CALIBRATION_SEED=30911713
NOISE_FRACTION=.0037

_N,_Q=roots_legendre(26)
_T,_W=roots_laguerre(36)


def meter(ticks,mark='any',d=(.68,1.24,1.38),ref=.71):
    return dict(ticks=ticks,read=mark,multipliers=list(d),background=ref)


def record(p,k,s,t,**kw):
    return dict(observable='force_record',scales=[.72,1.18,.83],widths=[.72,.58],tilt=k,tilt_power=p,settings=[s,t],
                relation='same',level_band=None,transverse_band=None,vertical_sign=0,normalization='conditional')|kw


def calibration_inputs():
    return [dict(observable='reference_force',drive=round(.27+1.42*(i+.31)/52,12)) for i in range(52)]


def hidden_inputs():
    groups=dict(divergent_third_force_balance=[],critical_transverse_window=[],finite_bank_conditional_repeat=[])
    for i in range(13):
        design=dict(scales=[.52+.071*i,1.36-.067*i,.55+.07*i],widths=[.36+.067*i,1.18-.066*i],
                    relation=('same','different','any')[i%3],vertical_sign=[0,1,-1,0][i%4])
        k=.36+.092*i
        l=[1.06+.065*i,4.8+.175*i] if i%3 else None
        y=[.13+.089*i,3.45+.26*i] if i%4 else None
        s=meter([4,i%4+1,4-i%4],['bank0','bank2','any','reference'][i%4])
        t=meter([4,4,3-i%4],['bank2','bank1','any','reference'][i%4],(.51,1.41,1.02),.36+.066*i)
        groups['divergent_third_force_balance'].append(record(i%4,k,s,t,**design,level_band=l,transverse_band=y,
                    normalization='coefficient' if i%2 else 'conditional'))
        s=meter([4,4,0],['bank2','any','reference'][i%3],(.46+.073*i,1.45-.071*i,1.42-.066*i),.32+.072*i)
        t=meter([4,5,i%2],['bank2','bank1','any'][i%3],(1.41,.57,1.27),.35+.077*i)
        groups['critical_transverse_window'].append(record(4,k,s,t,**design,level_band=l,transverse_band=y,
                    normalization='coefficient' if i%3==0 else 'conditional'))
        s=meter([6,5,0],'bank2',(.87,1.03,1.45),.32+.052*i)
        t=meter([5,6,0],'bank2',(.55,.91,1.39),.39+.061*i)
        design.pop('relation')
        design.pop('vertical_sign')
        groups['finite_bank_conditional_repeat'].append(record(i%3+5,k if i%2 else 0.,s,t,**design,
                    level_band=l,transverse_band=[0.,.81+.12*i] if i%2 else None,relation='same',
                    vertical_sign=-1 if i%3 else 0,normalization='conditional'))
    return groups


def _h(h):
    size=h*h
    if size>2:
        return _W@((1+_T/size)**(-1.5))/(2*size)
    return quad(lambda x:exp(-size*(1/x**2-1)),0.,1.,epsabs=3e-10)[0]


def _meter(s,u,y,p):
    growth=[1-s['ticks'][0]/4,1-s['ticks'][1]/4,p-s['ticks'][2]/4,0.]
    max_growth=max(growth)
    coefficients=[s['multipliers'][0]*u,s['multipliers'][1]*u,s['multipliers'][2]*y,s['background']]
    selected=[x if q==max_growth else 0. for x,q in zip(coefficients,growth)]
    norm=sum(selected)
    return [v/norm if s['read'] in ('any',j) else 0. for v,j in zip(selected,('bank0','bank1','bank2','reference'))]


def _joint(e,u,y,p,coef):
    a,b=[_meter(s,u,y,p) for s in e['settings']]
    total=sum(a)*sum(b)
    if e['relation']=='any':
        return total
    recurrence=sum(a[j]*b[j] for j in (0,1,3))
    if a[2]*b[2]:
        recurrence+=a[2]*b[2]*(1. if coef is None else _h(coef/sqrt(y)))
    return recurrence if e['relation']=='same' else total-recurrence


def _measure(e,g,marked):
    q=max(0.,1-e['tilt_power']/4) if e['tilt'] else 0.
    c=np.array(e['scales'])*g
    center=e['tilt']
    h=e['widths'][1]
    sign=e['vertical_sign'] if marked else 0
    left,right=(e['level_band'] or [1.,np.inf]) if marked else [1.,np.inf]
    low,high=(e['transverse_band'] or [0.,np.inf]) if marked else [0.,np.inf]
    if q>0:
        left=max(left,low/center)
        right=min(right,high/center)
        if left>=right:
            return 0.
        factor=c[2]*(2*h if sign==0 else h)/2/center**1.5
        fun=lambda x:exp(-3.5*x)*(_joint(e,exp(x),center*exp(x),q,None) if marked else 1.)
        return factor*quad(fun,log(left),min(log(right),28),epsabs=3e-12)[0]
    center=center if e['tilt_power']==4 else 0.
    rate=c[2]*sqrt(pi)/2
    if marked and sign>0 and center==0:
        return 0.
    a,b=log(left),min(log(right),28.)
    def inner(z):
        u=exp(z)
        t=center*u
        lo=max(low,0.,t+(0. if sign<0 else -h))
        hi=min(high,t+(0. if sign>0 else h))
        if hi<=lo:
            return 0.
        def integrand(y):
            x=rate/sqrt(y)
            f=x*exp(-x*x)/(sqrt(pi)*y)
            return f*_joint(e,u,y,0.,rate) if marked else f
        return exp(-2*z)*quad(integrand,lo,hi,epsabs=2e-13,epsrel=5e-8)[0]
    boundaries=[] if center==0. else [log(v/center) for breakpoint in (0.,low,high) for v in (breakpoint-h,breakpoint,breakpoint+h)
                                       if v>0 and np.isfinite(v)]
    return quad(inner,a,b,points=sorted(set(x for x in boundaries if a<x<b)),epsabs=2e-13,epsrel=5e-8)[0]


def _answer(e,g):
    if e['observable']=='reference_force':
        return e['drive']*g
    measure=_measure(e,g,True)
    if e['normalization']=='conditional':
        return measure/_measure(e,g,False)
    return measure*e['widths'][0]*g*g*e['scales'][0]*e['scales'][1]/2


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def _finite_bare(e,g,r):
    c=g*np.array(e['scales'])
    w,h=e['widths']
    p=e['tilt_power']/4
    q=max(0.,1-p) if e['tilt'] else 0.
    lo,hi=e['level_band'] or [1.,np.inf]
    sign=e['vertical_sign']
    root=c*sqrt(pi)/2
    def f(i,t):
        return (c[i]/2)*t**(-1.5)*np.exp(-root[i]**2/t)
    def column(u):
        total=r*u
        prog=r**(1-p)*e['tilt']*u
        lower=max(0.,prog+(0. if sign<0 else -h))
        upper=prog+(0. if sign>0 else h)
        if upper<=lower:
            return 0.
        f0=w*(_Q@f(0,total+w*_N))
        f2=erf(root[2]/sqrt(lower))-erf(root[2]/sqrt(upper)) if lower else 1-erf(root[2]/sqrt(upper))
        return f0*f(1,total)*f2*r**(3+1.5*q)
    return quad(column,lo,hi,epsabs=2e-10)[0]


def checks():
    g=TRUE_PARAMETER
    a=meter([4,4,0])
    p=record(2,.73,a,a,relation='any',level_band=[1.18,4.2],vertical_sign=-1,normalization='coefficient')
    finite=[_finite_bare(p,g,r) for r in (1e6,1e10)]
    limit=_answer(p,g)
    assert abs(finite[-1]-limit)<2e-5,(finite,limit)
    q=record(4,.73,a,a,relation='any',level_band=[1.18,4.2],vertical_sign=1,normalization='coefficient')
    critical=_finite_bare(q,g,1e7)
    expected=_answer(q,g)
    assert abs(critical-expected)<6e-8,(critical,expected)
    neg=_answer(record(7,1.1,a,a,relation='any',vertical_sign=1),g)
    assert neg==0
    return dict(finite_divergent_force=finite,divergent_force_limit=limit,finite_critical_force=critical,
                critical_force_limit=expected,one_sided_positive_mass=neg)
