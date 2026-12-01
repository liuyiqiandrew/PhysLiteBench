from math import exp, log, pi, sin, cos

import numpy as np
from scipy.integrate import quad
from scipy.special import k0, roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.109
CALIBRATION_SEED=30841941
NOISE_FRACTION=.0037

_Z,_W=roots_legendre(48)
_ANGLE=np.exp(2j*pi*(np.arange(86)+.29)/86)


def setting(read=-1,boost=(0,0),mult=(.63,1.31),ref=.77):
    return dict(read=read,boosts=list(boost),multipliers=list(mult),background=ref)


def record(tick=2,sep=.73,settings=None,band=None,out='conditional',**kw):
    d=dict(observable='quadrature_record',means=[[.36,-.21],[-.46,.31]],widths=[.78,1.15],separation=sep,tick=tick,
           offset=.19,width=.88,imag_band=band,settings=[setting(),setting()] if settings is None else settings,
           normalization=out)
    return d|kw


def calibration_inputs():
    return [dict(observable='reference_intensity',drive=round(.26+1.43*(i+.31)/52,12)) for i in range(52)]


def hidden_inputs():
    groups=dict(shared_logarithmic_amplitudes=[],critical_quadrature_overlap=[],rank_one_noncentral_fields=[])
    for i in range(13):
        design=dict(means=[[.76-.118*i,-.69+.092*i],[-.72+.113*i,.65-.101*i]],widths=[.58+.06*i,1.34-.062*i],
                    offset=-.58+.092*i,width=.47+.068*i)
        sep=.37+.094*i
        band=None if i%4==0 else [-3.51+.296*i,-.43+.307*i]
        options=[(0,1,(7,7),(7,7)),(0,0,(7,7),(7,7)),(2,2,(1,1),(1,1)),(0,2,(5,1),(0,1))]
        j,k,b,c=options[i%4]
        s=[setting(j,b),setting(k,c,(1.42,.52),.51)]
        groups['shared_logarithmic_amplitudes'].append(record(i%3+1,sep,s,band,
                      'coefficient' if i%4==2 else 'conditional',**design))
        f=[setting((0,1,2,-1)[i%4],(i%2,i%2)),setting((1,2,0,-1)[i%4],(0,0),(1.41,.55),1.33)]
        groups['critical_quadrature_overlap'].append(record(4,sep,f,band,'coefficient' if i%3==2 else 'conditional',**design))
        h=[setting((0,1,0,2,-1)[i%5],(2,2) if i%3==2 else (0,0)),setting((1,2,0,-1)[i%4],(0,0))]
        groups['rank_one_noncentral_fields'].append(record(2 if i%2 else 5,0. if i%2 else sep,h,band,
                       'coefficient' if i%3==1 else 'conditional',**design))
    return groups


def _restricted_depth(delta,settings):
    lows=[0.]
    highs=[delta]
    for st in settings:
        up,down=np.asarray(st['boosts'])/8
        junction=(delta+up-down)/2
        if st['read']==0:
            highs.extend([junction,up])
        elif st['read']==1:
            lows.extend([junction,delta-down])
        elif st['read']==2:
            lows.append(up)
            highs.append(delta-down)
    return max(0.,min(highs)-max(lows))


def _map(x,e):
    r,d,h=e['separation'],e['offset'],e['width']
    lo,hi=(d-h-x)/r,(d+h-x)/r
    if e['imag_band'] is not None:
        lo=max(lo,e['imag_band'][0])
        hi=min(hi,e['imag_band'][1])
    return max(0.,hi-lo)


def _angular(mu,variance,r,t):
    aa=np.abs(r*_ANGLE-mu[0])**2/variance[0]
    bb=np.abs(1j*t[:,None]*_ANGLE-mu[1])**2/variance[1]
    return 2/(pi*np.prod(variance))*np.exp(-aa-bb).mean(axis=1)


def _rank_one(e,mu,var,rho,marked):
    d,h=e['offset'],e['width']
    band=e['imag_band'] if marked else None
    extreme=16.
    breakpoints=[] if rho==0 else sorted([(d+h+1)/rho,(d+h-1)/rho,(d-h+1)/rho,(d-h-1)/rho])
    left=max(breakpoints[0] if breakpoints else -np.inf,band[0] if band else -np.inf)
    right=min(breakpoints[-1] if breakpoints else np.inf,band[1] if band else np.inf)
    if right<=left:
        return 0.
    def radial(r):
        lo=max(-extreme,left/r)
        hi=min(extreme,right/r)
        if lo>=hi:
            return 0.
        interior=[u/r for u in breakpoints]+[-5.,-2.7,-1.,0.,1.,2.7,5.]
        if marked and any(s['read'] in (0,1) and s['boosts'][0]==s['boosts'][1]>0 for s in e['settings']):
            interior.extend(r*k for k in (-4.,-1.,-.25,.25,1.,4.))
        splits=[lo,*sorted(set(v for v in interior if lo<v<hi)),hi]
        total=0.
        for low,high in zip(splits,splits[1:]):
            points=(high+low)/2+(high-low)/2*_Z
            center=d-rho*r*points
            length=np.maximum(0.,np.minimum(1.,center+h)-np.maximum(-1.,center-h))
            val=length*_angular(mu,var,r,points)
            if marked:
                for s in e['settings']:
                    read=s['read']
                    if read==-1:
                        continue
                    selectors=np.asarray([*s['boosts'],0])
                    mm=selectors==selectors.max()
                    if not mm[read]:
                        return 0.
                    intensities=np.broadcast_arrays(s['multipliers'][0]*r*r,s['multipliers'][1]*points**2,s['background'])
                    val*=intensities[read]/sum(x for x,k in zip(intensities,mm) if k)
            total+=(high-low)/2*(_W@val)
        return total
    return quad(radial,0.,extreme,points=[.11,.27,.58,1.05,2.21,4.6,8.5],epsabs=8e-9,epsrel=7e-8,limit=145)[0]


def _answer(e,g):
    if e['observable']=='reference_intensity':
        return (g*e['drive'])**2
    mu=g*(np.array(e['means'])[:,0]+1j*np.array(e['means'])[:,1])
    var=np.square(e['widths'])
    tick=e['tick']
    r=e['separation']
    conditional=e['normalization']=='conditional'
    if r and tick<4:
        delta=(4-tick)/4
        cut=[] if e['imag_band'] is None else [e['offset']+s*e['width']-r*v for s in (-1,1) for v in e['imag_band']]
        yvolume=quad(lambda x:_map(x,e),-1,1,points=[x for x in cut if -1<x<1],epsabs=2e-11)[0]
        depth=_restricted_depth(delta,e['settings'])
        if conditional:
            return (depth/delta)*yvolume/(4*e['width']/r)
        return 2*exp(-np.sum(np.abs(mu)**2/var))/(pi*np.prod(var))*depth*yvolume
    r=r if tick==4 else 0.
    result=_rank_one(e,mu,var,r,True)
    return result/_rank_one(e,mu,var,r,False) if conditional else result


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def _finite_central(e,epsilon):
    r=e['separation']
    tick=e['tick']/4
    angle=r*epsilon**tick
    re=epsilon*_Z[:,None]
    im=epsilon*(e['offset']+e['width']*_Z[None,:]-cos(angle)*_Z[:,None])/sin(angle)
    sd=e['widths'][0]*e['widths'][1]
    volume=2/(pi*sd**2)*k0(2*np.hypot(re,im)/sd)
    return e['width']*epsilon**tick/sin(angle)*(_W@volume@_W)


def checks():
    g=TRUE_PARAMETER
    zero=[[0.,0.],[0.,0.]]
    bare=record(3,.73,out='coefficient',means=zero,offset=.38)
    ep=[1.0e-15,1.e-23]
    finite=[_finite_central(bare,u) for u in ep]
    slope=(finite[1]-finite[0])/log(ep[0]/ep[1])
    q=_answer(bare,g)
    assert abs(slope-q)<5e-5,(finite,slope,q)
    central=record(5,.73,out='coefficient',means=zero,offset=.0,width=.89)
    exact=1.78/(central['widths'][0]*central['widths'][1])
    v=_answer(central,g)
    assert abs(exact-v)<3e-7,(exact,v)
    incompatible=record(1,.59,[setting(0,(7,7)),setting(1,(7,7))])
    assert _answer(incompatible,g)==0
    return dict(central_two_gate_finite=finite,central_logarithmic_slope=slope,leading_central_gate=q,
                rank_one_central=v,exact_rank_one=exact,shared_depth_incompatible=0.)
