from functools import lru_cache
from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx,gammainc,roots_jacobi,roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=.986
CALIBRATION_SEED=24798116
NOISE_FRACTION=.0037
NAMES=('first','second','untagged')


def setting(read='any',open=(1,1,1),shifts=(.41,-.51,.23)):
    return dict(read=read,open=[bool(x) for x in open],shifts=list(shifts))


def calorimeter(sample,band):
    return dict(sample=sample,band=list(band))


def experiment(a=None,b=None,**kw):
    e=dict(observable='calorimeter_record',variance=.88,ratio=.56,
           settings=[a or setting(),b or setting(shifts=(-.58,.76,-.32))],
           second_band=None,calorimeter=None,relation='any')
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='warm_energy',variance=round(float(v),12),inverse_temperature=round(float(t),12))
            for v in np.linspace(.542,1.235,8) for t in np.linspace(.089,.329,9)]


def hidden_inputs():
    a=[experiment(setting(read=r,open=m,shifts=(.72,-.38,.29)),
                  setting(read=s,open=n,shifts=(-.54,.81,-.47)),relation=k)
       for r,s,m,n in (('any','any',(1,1,1),(1,1,1)),('any','any',(1,0,1),(0,1,1)),
                       ('untagged','untagged',(0,1,1),(1,0,1)),('second','first',(1,1,0),(1,1,0)))
       for k in ('same','different','any')]
    b=[experiment(setting(read=r,open=m,shifts=shift),setting(read=s,open=n,shifts=(.31,-.73,.51)),
                  calorimeter=calorimeter(source,band),relation=k,ratio=q,variance=v)
       for source in ('full','remainder')
       for r,s,m,n,shift,band,k,q,v in (
         ('untagged','untagged',(0,0,1),(0,0,1),(.01,.03,.22),(.23,.61),'same',.52,.91),
         ('untagged','untagged',(1,1,1),(1,1,1),(-.49,.78,-.42),(2.05,8.13),'same',.73,1.21),
         ('first','first',(1,1,0),(1,0,1),(-.66,.71,.64),(.17,.53),'any',.36,.65),
         ('second','any',(0,1,1),(1,1,1),(-.75,.39,.65),(.23,1.41),'different',.58,.91),
         ('any','any',(1,1,1),(1,1,1),(.84,.63,-.55),(4.3,15.6),'same',.43,1.19),
         ('any','any',(0,1,1),(1,0,1),(-.83,.51,.38),(.42,.99),'different',.64,.54))]
    c=[experiment(setting(r,open=m,shifts=(.71,-.53,.38)),setting(s,open=n,shifts=(-.45,.56,-.62)),
                  second_band=sb,calorimeter=gate,relation=k)
       for sb,gate,r,s,m,n,k in (
          ([0,.17],calorimeter('full',(.16,.49)),'any','any',(1,1,1),(1,1,1),'any'),
          ([.81,.97],calorimeter('full',(.16,.49)),'any','any',(1,1,1),(1,1,1),'any'),
          ([0,.17],calorimeter('remainder',(.16,.49)),'any','any',(1,1,1),(1,1,1),'any'),
          ([.81,.97],calorimeter('remainder',(.16,.49)),'any','any',(1,1,1),(1,1,1),'any'),
          ([.13,.56],calorimeter('full',(.69,2.51)),'first','any',(1,1,0),(1,0,1),'same'),
          ([.61,1],calorimeter('full',(1.13,5.28)),'untagged','untagged',(0,1,1),(1,0,1),'same'),
          ([.14,.68],calorimeter('remainder',(.37,.83)),'untagged','untagged',(0,1,1),(0,1,1),'different'),
          ([.69,.81],None,'any','second',(1,1,0),(0,1,1),'same'),
          ([0,.045],calorimeter('full',(.31,.58)),'second','untagged',(0,1,1),(0,1,1),'different'),
          ([.22,.73],None,'any','any',(1,0,1),(0,1,1),'same'))]
    return dict(switched_draws=a,full_and_residual_calorimetry=b,prepared_second_tag_share=c)


@lru_cache(maxsize=12)
def _uniform(n):
    q,w=roots_legendre(n)
    return (q+1)/2,w/2


@lru_cache(maxsize=8)
def _arcsine(n):
    with np.errstate(divide='ignore',invalid='ignore'):
        x,w=roots_jacobi(n,-.5,-.5)
    return (x+1)/2,w/w.sum()


def _integral(e,rem,n):
    gate=e['calorimeter']
    scale=1/(16*e['ratio']*e['variance'])
    if gate is None:
        lo,hi=0.,np.sqrt(48.)
    else:
        k=scale/rem if gate['sample']=='full' else scale
        lo=np.sqrt(np.minimum(48.,k/gate['band'][1]))
        hi=np.sqrt(np.minimum(48.,k/gate['band'][0]))
    x,w=_uniform(n)
    lo,hi=np.asarray(lo),np.asarray(hi)
    z=lo[...,None]+(hi-lo)[...,None]*x
    mass=4/np.sqrt(np.pi)*z*z*np.exp(-z*z)
    repeat=1.-np.sqrt(np.pi)*z*erfcx(z)
    return (mass @ w)*(hi-lo),(mass*repeat @ w)*(hi-lo)


def _one(e,gain,n=74):
    if e['observable']=='warm_energy':
        return -gain**2*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/gain
    first,uf=_arcsine(n)
    t,vf=_uniform(n)
    lo,hi=[0.,1.] if e['second_band'] is None else e['second_band']
    second=lo+(hi-lo)*t*t
    vw=vf*(hi-lo)*t/np.sqrt(second)
    u=first[:,None]
    v=second[None,:]
    r=(1-u)*(1-v)
    weights=(u,(1-u)*v,r)
    data=[]
    for stage in e['settings']:
        mass=[w*np.exp(2*c*s)*a for w,s,a in zip(weights,stage['shifts'],stage['open'])]
        den=sum(mass)
        data.append([w/den if stage['read'] in ('any',name) else 0. for name,w in zip(NAMES,mass)])
    accepted,recurrent=_integral(e,r,39)
    answer=np.zeros_like(r)
    for i,j in product(range(3),repeat=2):
        if e['relation']=='any':
            multiplier=accepted
        elif e['relation']=='same':
            multiplier=(recurrent if i==2 else accepted) if i==j else 0.
        else:
            multiplier=(accepted-recurrent if i==2 else 0.) if i==j else accepted
        answer+=data[0][i]*data[1][j]*multiplier
    return float(uf @ answer @ vw)


def predict(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    zero=setting(shifts=(0.,0.,0.))
    e=experiment(zero,zero,relation='same')
    baseline=_one(e,g)
    assert abs(baseline-.5)<2e-13
    trivial=experiment(calorimeter=calorimeter('full',(.18,.77)))
    scale=1/(16*trivial['ratio']*trivial['variance'])
    exact=gammainc(.5,scale/.18)-gammainc(.5,scale/.77)
    computed=_one(trivial,g)
    assert abs(exact-computed)<2e-9
    zs=[.035,.61,3.7,28.]
    palm=[]
    for z in zs:
        value=quad(lambda y: np.sqrt(y)*np.exp(-y)/(np.sqrt(np.pi)*(z+y)),0.,np.inf,epsabs=2e-12)[0]
        exact_=1.-np.sqrt(np.pi*z)*erfcx(np.sqrt(z))
        palm.append(abs(value-exact_))
    assert max(palm)<1e-10
    groups=hidden_inputs()
    cases=sum(groups.values(),[])[::3]
    err=max(abs(_one(e,g,74)-_one(e,g,105)) for e in cases)
    assert err<2e-7
    lower,upper=[_one(groups['prepared_second_tag_share'][i],g) for i in (0,1)]
    assert lower>.08 and upper<lower/15
    return dict(unfiltered_original_site_repeat=baseline,original_mass_stable_band=[computed,exact],
                independent_positive_palm_error=max(palm),share_quadrature_refinement_error=err,
                full_mass_gate_low_and_high_second_share=[lower,upper])
