from math import exp,pi,sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx,roots_legendre
from scipy.stats import qmc

PARAMETER='gain'
TRUE_PARAMETER=1.118
CALIBRATION_SEED=31081791
NOISE_FRACTION=.0037

_X,_W=roots_legendre(6)
NAMES={'tag0':(0,),'tag1':(1,),'rest0':(2,),'rest1':(3,),'bank0':(0,2),'bank1':(1,3),
       'reference':(4,),'any':(0,1,2,3,4)}


def meter(ticks=(0,0),read='any',mul=(.87,1.21),ref=.71):
    return dict(ticks=list(ticks),read=read,multipliers=list(mul),background=ref)


def record(a,b,**kw):
    return dict(observable='amplitude_record',scales=[.74,1.23],totals=[1.61,2.07],settings=[a,b],mass_depth_bands=[None,None],
                amplitude_depth_band=None,relation='same',normalization='conditional')|kw


def calibration_inputs():
    return [dict(observable='reference_resistance',drive=round(.27+1.41*(i+.32)/52,12)) for i in range(52)]


def hidden_inputs():
    groups=dict(four_depth_factors=[],two_meter_depth_competition=[],residue_and_tag_identity=[])
    for i in range(13):
        common=dict(scales=[.49+.073*i,1.39-.073*i],totals=[.48+.388*i,5.49-.397*i])
        sign=[None,[.11,.58],[.43,.91],[.0,.38]][i%4]
        depth=[None if i%3 else [.02+.007*i,.54+.012*i],None if i%2 else [.05+.014*i,.41+.017*i]]
        u,v=.40+.084*i,1.47-.084*i
        a=meter((0,0),'any',(u,v),.31+.079*i)
        b=meter((0,0),'any',(v,u),1.41-.081*i)
        groups['four_depth_factors'].append(record(a,b,**common,amplitude_depth_band=sign,mass_depth_bands=depth,
                                                   relation='any',normalization='coefficient' if i%3 else 'conditional'))
        a=meter((1+i%8,11-i%7),['tag0','bank1','any','rest0'][i%4],(u,v),.31+.079*i)
        b=meter((8-i%5,1+i%9),['tag0','bank0','any','reference'][i%4],(v,u),1.41-.081*i)
        groups['two_meter_depth_competition'].append(record(a,b,**common,amplitude_depth_band=sign,mass_depth_bands=depth,
                      relation=['same','different','any'][i%3],normalization='coefficient' if i%3==2 else 'conditional'))
        a=meter((i%6,i%7),['rest0','rest1','tag0','reference'][i%4],(u,v),.31+.079*i)
        b=meter((i%5,1+i%6),['rest0','rest1','tag0','reference'][i%4],(v,u),1.41-.081*i)
        groups['residue_and_tag_identity'].append(record(a,b,**common,amplitude_depth_band=sign,mass_depth_bands=depth,
                            relation='same' if i%3 else 'different'))
    groups['two_meter_depth_competition'].append(record(meter((3,6),'any'),meter((7,2),'any'),
                                 amplitude_depth_band=[.27,.75],mass_depth_bands=[[.09,.31],[.13,.54]]))
    return groups


def _identity(z):
    return quad(lambda u:exp(-z*z*(1/u**2-1)),0.,1.,epsabs=3e-12)[0]


def _outcome(e,x,y,h):
    states=[]
    A,B=e['totals']
    for s in e['settings']:
        scores=[s['ticks'][0]/8-2*x,s['ticks'][1]/8-2*y,0.]
        top=int(np.argmax(scores))
        p,q=s['multipliers']
        w=np.array([0.,0.,A*p,B*q,s['background']]) if top==2 else np.eye(5)[top]
        mask=NAMES[s['read']]
        states.append([v/w.sum() if i in mask else 0. for i,v in enumerate(w)])
    p,q=states
    same=sum(w*v*f for w,v,f in zip(p,q,[1.,1.,*h,1.]))
    return same if e['relation']=='same' else sum(p)*sum(q)-(same if e['relation']=='different' else 0.)


def _volume(e,g):
    s=e['totals']
    c=g*np.array(e['scales'])
    h=[_identity(v) for v in c*sqrt(pi)/(2*np.sqrt(s))]
    (lo,hi),(l0,h0)=[d or [0,1] for d in e['mass_depth_bands']]
    m,n=e['amplitude_depth_band'] or [0,1]
    hi=min(hi,n)
    if hi<=lo:
        return 0.
    knobs=[np.asarray(s['ticks'])/8 for s in e['settings']]
    cuts=[lo,hi,m,*[tau/2 for tau,_ in knobs]]
    lines=[(0.,v) for v in (l0,h0,1-m,1-n)] + [(-1.,1.)]
    for p,q in knobs:
        lines.extend([(0.,q/2),(1.,(q-p)/2)])
    for i,(a,b) in enumerate(lines):
        cuts.extend((d-b)/(a-c) for c,d in lines[i+1:] if a!=c)
    points=sorted(set(t for t in cuts if lo<=t<=hi))

    def column(x):
        upper=min(h0,1-max(m,x))
        if upper<=l0:
            return 0.
        ys=[l0,upper,*[a*x+b for a,b in lines if l0<a*x+b<upper]]
        cuts=sorted(set(ys))
        measure=0.
        for r,s in zip(cuts,cuts[1:]):
            average=(r+s)/2
            z=min(n,1-average)-max(x,m)
            measure+=(s-r)*z*_outcome(e,x,average,h)
        return measure

    def segment(a,b):
        x=(a+b)/2+(b-a)/2*_X
        return (b-a)/2*(_W@np.array([column(t) for t in x]))
    return 6*sum(segment(a,b) for a,b in zip(points,points[1:]))


def _answer(e,g):
    if e['observable']=='reference_resistance':
        return e['drive']*g
    v=_volume(e,g)
    return v if e['normalization']=='conditional' else v*g*g*np.prod(e['scales'])/(3*pi*np.prod(e['totals']))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def _finite(e,g,level,draws):
    # Integrate the actual finite product gate over the subevent where
    # each of its four positive factors is at most one.
    points=np.sort(draws[:,:3],axis=1)
    delta=-np.log(draws[:,3])
    u=np.diff(np.c_[np.zeros(len(delta)),points,np.ones(len(delta))],axis=1)*(1+delta[:,None]/level)
    x=np.exp(-level*u)
    root=g*np.array(e['scales'])*sqrt(pi)/2
    total=np.array(e['totals'])
    mass=x[:,::2]**2
    residual=total-mass
    v=root/np.sqrt(total)
    density=(2/sqrt(pi))*v*total*residual**(-1.5)*np.exp(-v*v*mass/residual)
    mark=np.sqrt(2/pi)*np.exp(-x[:,1::2]**2/2)
    product=(density*mark).prod(axis=1)*(1+delta/level)**3/6
    p=[]
    theta=root/np.sqrt(residual)
    h=1-sqrt(pi)*theta*erfcx(theta)
    for s in e['settings']:
        gain=np.array(s['multipliers'])
        logtags=np.log(gain)+level*(np.array(s['ticks'])/8-2*u[:,::2])
        energy=np.c_[logtags,np.log(residual*gain),np.full(len(u),np.log(s['background']))]
        w=np.exp(energy-energy.max(axis=1)[:,None])
        selectable=np.zeros(5)
        selectable[list(NAMES[s['read']])]=1.
        p.append(w/w.sum(axis=1)[:,None]*selectable)
    mass=p[0].sum(axis=1)*p[1].sum(axis=1)
    ident=(p[0]*p[1]*np.c_[np.ones((len(u),2)),h,np.ones(len(u))]).sum(axis=1)
    prob=ident if e['relation']=='same' else mass-ident if e['relation']=='different' else mass
    for v,band in zip([u[:,0],u[:,2],u[:,:2].sum(axis=1)],e['mass_depth_bands']+[e['amplitude_depth_band']]):
        if band is not None:
            prob*=((v>=band[0])&(v<=band[1]))
    return float(np.mean(product*prob))


def checks():
    g=TRUE_PARAMETER
    l,r=.19,.73
    d=record(meter(),meter(),amplitude_depth_band=[l,r],relation='any')
    fact=(3*r*r-2*r**3)-(3*l*l-2*l**3)
    p=_answer(d,g)
    assert abs(p-fact)<2e-12,(p,fact)
    e=record(meter((3,6),'any'),meter((7,2),'any'),amplitude_depth_band=[.25,.73],
             mass_depth_bands=[[.09,.42],None],normalization='coefficient')
    mark=_answer(e,g)
    points=qmc.Sobol(d=4,scramble=True,seed=661377).random_base2(17)
    parts=[_finite(e,g,L,points) for L in (75.,220.,680.)]
    assert abs(parts[-1]-mark)<.024*mark,(parts,mark)
    plain=record(meter(),meter(),relation='any')
    assert abs(_answer(plain,g)-1)<2e-12
    return dict(beta_amplitude_depth=p,finite_marked_coefficients=parts,marked_limit=mark)
