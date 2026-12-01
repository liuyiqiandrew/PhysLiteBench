from math import exp, pi, sqrt

import numpy as np
from scipy.special import erfc, roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.103
CALIBRATION_SEED=30126847
NOISE_FRACTION=.0037


def probe(T=.61,flux=-.78,phase=.37,coefficient=1.52):
    return dict(temperature=T,flux=flux,phase=phase,coefficient=coefficient)


def record(a=None,b=None,**kw):
    defaults=dict(observable='winding_record',scale=.76,total_band=[.61,8.27],winding_shift=0,
                  relation='same',normalization='conditional')
    return dict(settings=[a or probe(),b or probe(1.19,.94,-.71,-1.03)],**{**defaults,**kw})


def calibration_inputs():
    return [dict(observable='reference_variance',temperature=round(.27+1.27*(i+.19)/51,12)) for i in range(51)]


def hidden_inputs():
    same,distinct,full=[],[],[]
    for i in range(13):
        a=probe(.43+.078*i,-2.2+.331*i,.51-.116*i,1.8+.098*i)
        b=probe(1.39-.069*i,2.38-.351*i,-.77+.154*i,-1.13-.158*i)
        band=[.31+.081*i,2.18+.76*i] if i%3!=1 else [7.13+.16*i,17.7+.51*i]
        same.append(record(a,b,scale=.51+.073*i,total_band=band,winding_shift=(0,1,-1,2,None)[i%5],
                           normalization=('conditional','joint','conditional')[i%3]))
        a=probe(1.39-.067*i,2.57-.355*i,-1.1+.166*i,-2.9+.153*i)
        b=probe(.45+.063*i,-2.34+.341*i,.65-.137*i,1.44+.119*i)
        band=[.67+.11*i,4.13+.51*i] if i%2 else [9.62-.42*i,23.71-.61*i]
        distinct.append(record(a,b,scale=1.38-.069*i,total_band=band,winding_shift=(None,1,-2,0,3)[i%5],
                               relation='different',normalization=('conditional','conditional','joint')[i%3]))
    for i in range(12):
        a=probe(.79+.047*i,-1.17+.231*i,1.43-.203*i,(i-4)*.48)
        b=probe(1.24-.055*i,1.17-.197*i,-1.39+.215*i,(5-i)*.5)
        full.append(record(a,b,scale=.63+.051*i,total_band=[1.45+.17*i,13.78+.62*i],relation='any',
                           winding_shift=(None,1,-1,2,-2,0)[i%6],normalization=('joint','conditional')[i%2]))
    return dict(actual_bond_repeat_conditioned_on_winding=same,distinct_bonds_and_thermal_fluctuations=distinct,
                joint_winding_and_probe_normalization=full)


def _gauss(n,l,h):
    q,w=roots_legendre(n)
    return (l+h)/2+q*(h-l)/2,w*(h-l)/2


def _pack(s,e,f,v):
    p,q=e['settings']
    m=np.arange(-15,16)
    d=e['winding_shift']
    def terms(setting,phase_number):
        T=setting['temperature']
        angle=2*pi*phase_number-setting['flux']
        W=np.exp(-angle**2/(2*T*s))
        return angle,W
    x,A=terms(p,m)
    y,B=terms(q,m)
    a=A/A.sum()
    b=B/B.sum()
    z=p['coefficient']
    r=q['coefficient']
    first=.5*(1+np.exp(-.5*z*z*p['temperature']*s*f*(1-f))[...,None]*np.cos(p['phase']+z*f[...,None]*x))
    if d is not None:
        y,C=terms(q,m+d)
        b=C/B.sum()
    second=.5*(1+np.exp(-.5*r*r*q['temperature']*s*v*(1-v))[...,None]*np.cos(q['phase']+r*v[...,None]*y))
    if d is None:
        return (first@a)*(second@b),1.
    locked=a*b
    return (first*second)@locked,float(locked.sum())


def _integral(e,g,N=34,radial_order=10):
    if e['observable']=='reference_variance':
        return g*e['temperature']
    scale=g*e['scale']*sqrt(pi)
    a,b=e['total_band']
    y,v=_gauss(N,np.log(a),np.log(b))
    s=np.exp(y)
    k=scale/(2*np.sqrt(s))
    mass=v*k*np.exp(-k*k)/sqrt(pi)
    nodes=[]
    grid=(0.,.046,.126,.274,.52,.86,1.32,2.02,3.08,4.54,6.3,7.7)
    for a,b in zip(grid[:-1],grid[1:],strict=True):
        nodes.append(_gauss(radial_order,a,b))
    x,w=np.hstack(nodes)
    w=w*np.exp(-x*x)
    u,v=_gauss(27,0,pi/2)
    split=np.sin(u)**2
    wt=v*2/pi
    ans,lock=0.,0.
    for s0,k0,wt0 in zip(s,k,mass,strict=True):
        h=x*x/(k0*k0+x*x)
        total=0.
        if e['relation']!='different':
            r,P=_pack(s0,e,h,h)
            total+=w@(r*h)*2/sqrt(pi)
        if e['relation']!='same':
            f=h[:,None]*split
            v=h[:,None]-f
            r,P=_pack(s0,e,f,v)
            total+=(w*2*k0*x/np.sqrt(k0*k0+x*x))@r@wt
        ans+=wt0*total
        lock+=wt0*P
    return float(ans/lock if e['normalization']=='conditional' else ans)


def _pareto_laplace(co,scale,N):
    t=co*(scale/N)**2
    sl=-np.expm1(-t)+sqrt(pi*t)*erfc(sqrt(t))
    return exp(N*np.log1p(-sl))


def predict(inputs,gain):
    return np.array([_integral(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=record(probe(.81,-.51,.63,0.),probe(1.21,.83,.93,0.),winding_shift=1,relation='any')
    exact=np.cos(.63/2)**2*np.cos(.93/2)**2
    actual=_integral(e,g)
    assert abs(actual-exact)<2e-9,(actual,exact)
    e=record()
    a=_integral(e,g)
    b=_integral(e,g,N=49,radial_order=14)
    assert abs(a-b)<3e-8,(a,b)
    scale=g*e['scale']
    finite=[_pareto_laplace(.81,scale,k) for k in (80,320,1280)]
    LT=exp(-scale*sqrt(pi*.81))
    assert abs(finite[-1]-LT)<abs(finite[0]-LT)/13,(finite,LT)
    comp=np.array([.17,.69,.32,1.24,.74,.51])
    r=comp/comp.sum()
    T=.71
    K=np.eye(len(r))-r[:,None]
    C=(K*(T*comp)[None,:])@K.T
    assert np.max(abs(np.diag(C)-T*comp*(1-r)))<3e-16
    return dict(finite_pareto_ring_laplace=finite,levy_limit=LT,exact_thermal_constraint_covariance=np.diag(C).tolist(),
                normalized_zero_coefficients=actual,reference_refinement=[a,b])
