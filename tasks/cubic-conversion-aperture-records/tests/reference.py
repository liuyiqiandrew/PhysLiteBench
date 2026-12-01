from cmath import phase, sqrt
from math import acos, exp, pi

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.148
CALIBRATION_SEED=942588177
NOISE_FRACTION=.004
NODES,WEIGHTS=roots_legendre(24)


def bank(**kw):
    return dict(weight=.79,prior_tick=0,means=[.62,-.45],widths=[.82,1.22],shape=.86,
                radius=.67,mode='fold',sign=1,offset=[-.64,.56],aperture_tick=3,offset_tick=3)|kw


def setup(**kw):
    return dict(observable='aperture_record',banks=[bank(),bank(sign=-1,weight=1.23,shape=.61)],
                read_bank=0,probe=[.53,-.36,.43])|kw


def calibration_inputs():
    return [dict(observable='reference_force',drive=.25+1.33*(i+.45)/52) for i in range(52)]


def _order(b):
    q=b['aperture_tick']
    return 2*q if b['mode']=='regular' else 2*q-min(q,b['offset_tick'])


def hidden_inputs():
    groups={'resolved_or_overlapped_inverse_paths':[],'stationary_fold_and_regular_bank_ties':[],
            'complex_plane_probe_weights':[]}
    for i in range(13):
        j=i%4
        a=bank(mode=['regular','fold','fold','regular'][j],weight=.46+.076*i,
               means=[.39+.041*i,-.53+.061*i],widths=[.49+.062*i,1.35-.061*i],
               shape=.48+.066*i,radius=.47+.054*i,sign=[1,-1,1,-1][j],
               offset=[[.38+.057*i,.31+.065*i],[-.51-.046*i,.47],[.47+.054*i,0.],[-.74,.92-.044*i]][j],
               aperture_tick=[3,4,2,3][j],offset_tick=[5,2,2,3][j])
        b=bank(mode=['fold','fold','fold','regular'][j],weight=1.41-.073*i,
               means=[-.62+.082*i,.73-.065*i],widths=[1.37-.061*i,.65+.052*i],
               shape=1.42-.073*i,radius=1.31-.059*i,sign=[-1,-1,-1,1][j],
               offset=[[-.72,.36+.070*i],[.61+.037*i,.55],[.87-.043*i,.51],[.54-.040*i,-.38-.065*i]][j],
               aperture_tick=[3,5,4,3][j],offset_tick=[3,6,3,1][j])
        k,l=_order(a),_order(b)
        p=max(k,l)
        x=a|dict(prior_tick=p-k)
        y=b|dict(prior_tick=p-l)
        e=setup(banks=[x,y],read_bank=[0,1,-1,0][j])
        groups['resolved_or_overlapped_inverse_paths'].append(e|dict(probe=[.48-.073*i,-.63+.092*i,.27+.022*i]))
        groups['stationary_fold_and_regular_bank_ties'].append(e|dict(probe=None,read_bank=[0,0,1,1][j]))
        groups['complex_plane_probe_weights'].append(e|dict(banks=[x,y|dict(prior_tick=y['prior_tick']+1)],
                                             probe=[.71-.106*i,.38-.064*i,.41],read_bank=-1))
    return groups


def _circle(D,R,f,adaptive=True):
    d=abs(D)
    start=max(0.,d-R)
    end=d+R
    a=phase(D)
    def radial(r):
        if d==0. or r+d<=R:
            half=pi
        else:
            v=(R**2-(r-d)**2)/(2*r*d)
            half=acos(min(1.,max(-1.,1-v)))
        y=r*np.exp(1j*(a+half*NODES))
        return half*(WEIGHTS @ f(y,r))
    interior=max(0.,R-d)
    points=[interior] if start<interior<end else []
    if adaptive:
        return quad_vec(radial,start,end,points=points,epsabs=4e-11)[0]
    bounds=[start,*points,end]
    return sum((h-l)/2*sum(w*radial((l+h)/2+(h-l)*x/2)
                          for x,w in zip(NODES,WEIGHTS))
               for l,h in zip(bounds,bounds[1:]))


def _bank(e,b,g):
    d=complex(*b['offset'])
    R=b['radius']
    a=b['shape']
    P=e['probe']
    def probe(z):
        if P is None:
            return np.ones_like(z,dtype=float)
        return np.exp(-np.abs(z/g-complex(*P[:2]))**2/(2*P[2]**2))
    h,q=b['offset_tick'],b['aperture_tick']
    if b['mode']=='regular':
        root=np.polynomial.polynomial.polyroots([-d,-3*a*a,0.,1.])
        den=pi*R*R/np.abs(3*root*root-3*a*a)**2
        m=np.array([den.sum(),den @ probe(root)])
    else:
        k=3*a*b['sign']
        if h<q:
            pair=np.array([sqrt(d/k),-sqrt(d/k)])
            single=pi*R*R/(4*abs(d*k))
            m=single*np.array([2.,probe(pair).sum()])
        else:
            def out(y,_):
                x=np.sqrt(y/k)
                return np.column_stack([np.full(len(y),2.),probe(x)+probe(-x)])/(4*abs(k))
            m=_circle(d if h==q else 0.,R,out)
    s=np.array(b['widths'])
    weight=b['weight']*exp(-.5*np.sum((np.array(b['means'])/s)**2))/s.prod()
    return b['prior_tick']+_order(b),m*weight


def _relative(e,g):
    got=[_bank(e,b,g) for b in e['banks']]
    best=min(k for k,_ in got)
    den=sum(p[0] for k,p in got if k==best)
    num=sum(p[1] for j,(k,p) in enumerate(got) if k==best and e['read_bank'] in (-1,j))
    return num/den


def predict(items,g):
    return np.array([g*e['drive'] if e['observable']=='reference_force' else _relative(e,g) for e in items])


def _finite(e,b,g,ε):
    t=ε**.25
    q,h=b['aperture_tick'],b['offset_tick']
    K=b['shape']
    d=complex(*b['offset'])
    f=b['mode']=='fold'
    C=b['sign']*K if f else 0.
    ds=-2*C**3
    if f:
        d*=t**h
    g0=e['probe']
    S=np.asarray(b['widths'])
    M=np.asarray(b['means'])
    def invert(y,height):
        vals=[]
        for u in y:
            roots=np.roots([1.,0.,-3*K*K,-u-ds])
            points=np.stack([roots.real,roots.imag],axis=1)*t/g
            density=np.exp(-.5*np.sum(((points-M)/S)**2,axis=1))/S.prod()
            mass=density/np.abs(3*roots*roots-3*K*K)**2
            x=(roots-C)/(g*t**(min(h,q)/2) if f else g)
            mark=(np.exp(-abs(x-complex(*g0[:2]))**2/(2*g0[2]**2)) if g0 is not None else np.ones(3))
            vals.append([mass.sum(),mass @ mark])
        return np.asarray(vals)*height
    scale=t**_order(b)
    return _circle(d,b['radius']*t**q,invert,adaptive=False)/scale


def checks():
    cases=[(bank(),[.32,-.21,.42]),(bank(aperture_tick=4,offset_tick=2),[.18,.59,.35]),
           (bank(aperture_tick=2,offset_tick=5,sign=-1),[-.51,.29,.49]),
           (bank(mode='regular'),[.31,-.38,.42])]
    regular=[]
    for b,p in cases:
        e=setup(probe=p)
        _,m=_bank(e,b,TRUE_PARAMETER)
        lit=_finite(e,b,TRUE_PARAMETER,1e-10)
        assert abs(m[1]/m[0]-lit[1]/lit[0])<.009,(b,m,lit)
        regular.append([m[1]/m[0],lit[1]/lit[0]])
    return dict(finite_cubic_and_simplified_ratios=regular)
