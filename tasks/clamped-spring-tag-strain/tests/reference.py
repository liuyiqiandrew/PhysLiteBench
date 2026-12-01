from functools import lru_cache

import numpy as np
from scipy.special import gammainc,gammaincc,gammainccinv,gammaincinv
from scipy.stats import qmc

PARAMETER='gain'
TRUE_PARAMETER=1.094
CALIBRATION_SEED=26578123
NOISE_FRACTION=.0037


def probe(v,c,w):
    return dict(vector=list(v),center=c,width=w)


def setup(m=(.52,1.55),r=(.31,-.43),d=.73,T=.88,p=()):
    return dict(multipliers=list(m),rest=list(r),clamp=d,temperature=T,probes=list(p))


def experiment(a=None,b=None,**kw):
    e=dict(observable='strain_record',scale=.79,total_band=None,settings=[a or setup(),b or setup((1.24,.68),(-.51,.49),-.38,1.15)])
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='reference_compliance',drive=round(float(v),12)) for v in np.linspace(.233,1.681,54)]


def hidden_inputs():
    a=[]
    for p,q in ((probe((.86,.91),.1,.24),probe((.84,.89),-.29,.31)),
                (probe((.79,-.83),-.34,.22),probe((.82,.71),.36,.29)),
                (probe((.43,-.69),.67,.34),probe((-.35,.78),-.48,.24))):
        u=setup((.97,1.51),(.21,-.32),.54,.83,[p,q])
        a.extend((experiment(u,setup()),experiment(dict(u,probes=[p]),dict(u,probes=[q])),
                  experiment(dict(u,probes=[p,p]),setup()),experiment(dict(u,probes=[p]),setup())))
    b=[experiment(setup((.35,1.49),(-.39,.51),1.07,.65,[probe(x,.71,w),probe(y,-.28,.23)]),
                  setup((1.62,.38),(.61,-.45),-.67,1.21,[probe(z,.18,.48)]),total_band=q,scale=s)
       for q,x,y,z,w,s in (([.35,1.12],(.86,-.14),(-.29,.71),(.86,.32),.19,.49),
                            ([.99,2.81],(.8,.78),(.72,-.71),(-.4,.88),.22,.67),
                            ([5.37,20.3],(.62,-.69),(.79,.19),(.33,-.81),.29,1.19),
                            ([2.12,6.3],(-.68,.74),(.26,.84),(.24,.89),.44,1.23),
                            ([12.1,21.8],(.63,.74),(.27,-.74),(.61,-.72),.42,.87),
                            (None,(.84,-.85),(-.32,-.69),(.71,.68),.18,.58),
                            ([.56,1.93],(-.23,.87),(.84,.15),(.78,-.56),.28,1.18),
                            ([1.52,3.58],(.37,.88),(-.52,.74),(-.47,-.83),.47,.53),
                            ([.39,1.07],(.83,.76),(-.71,.73),(.64,.66),.19,.88),
                            ([.36,2.41],(.89,-.83),(.61,.67),(.83,.55),.38,1.22))]
    c=[experiment(setup(m,r,h,T,p),setup((.31,1.62),(-.63,.51),1.41,.53,[probe((.81,-.67),-.71,.49)]),
                  total_band=b,scale=.86)
       for m,r,h,T,p,b in (
            ((.29,1.71),(.72,-.69),1.61,1.52,[probe((.91,.91),1.09,.18)],None),
            ((1.71,.29),(.68,-.61),-1.59,.43,[probe((.91,.91),-1.09,.18)],None),
            ((.69,.41),(-.53,.67),.69,.84,[probe((.91,-.46),.53,.29),probe((.42,.74),.25,.22)],[1.19,5.13]),
            ((1.,1.),(.0,.0),.0,1.37,[probe((.8,.8),.08,.21),probe((.8,-.8),-.02,.38)],[4.17,19.1]),
            ((.33,1.63),(-.61,-.67),-.83,1.31,[probe((.27,-.84),.77,.24)],None),
            ((1.53,.43),(.18,.59),-.41,.66,[probe((-.53,-.72),-.71,.22),probe((.83,.24),.65,.53)],[.7,2.54]),
            ((.51,1.5),(-.61,.69),-.68,.64,[probe((0.,0.),.32,.32)],None),
            ((1.66,.72),(.7,-.51),.43,1.38,[probe((.89,.39),.91,.21),probe((.88,.38),-.68,.44)],[.45,3.94]))]
    return dict(clamp_covariance_and_shared_probes=a,tagged_compliance_and_total_gates=b,retuned_rest_lengths=c)


@lru_cache(maxsize=6)
def _sample(n,seed):
    x,y,z=qmc.Sobol(3,scramble=True,seed=seed).random_base2(n).T
    u=np.sin(np.pi*x/2)**2
    v=(1-u)*y*y
    w=(1-u)*(1-y*y)
    return u,v,w,z


def _detector(stage,R0,R1,U):
    probes=stage['probes']
    if not probes:
        return 1.
    r=np.array([R0*stage['multipliers'][0],R1*stage['multipliers'][1],U]).T
    spreads=r*stage['temperature']
    matrix=np.array([[1.,1.,1.]]+[p['vector']+[0.] for p in probes])
    width=np.array([0.]+[p['width'] for p in probes])
    E=np.asarray([stage['clamp']]+[p['center'] for p in probes])-matrix @ np.r_[stage['rest'],0.]
    C=(matrix[None,:,:]*spreads[:,None,:]) @ matrix.T+np.diag(width**2)
    Q=np.linalg.solve(C,np.broadcast_to(E,(len(r),len(E)))[...,None])[...,0] @ E
    clamp_var=C[:,0,0]
    _,logdet=np.linalg.slogdet(C)
    return np.exp(.5*(np.log(clamp_var)-logdet-Q+E[0]**2/clamp_var))*np.prod(width[1:])


def _one(e,g,power=17,seed=351622):
    if e['observable']=='reference_compliance':
        return g*e['drive']
    a,b,w,z=_sample(power,seed)
    f=np.pi*g*e['scale']/(4*w)
    if e['total_band'] is None:
        mass=gammaincinv(1.5,z)
        accept=1.
    else:
        l,h=e['total_band']
        low=gammaincc(1.5,f/l)
        high=gammaincc(1.5,f/h)
        accept=high-low
        u=np.maximum(np.finfo(float).tiny,np.minimum(np.nextafter(1.,0.),low+z*accept))
        mass=gammainccinv(1.5,u)
    v=f/mass
    s,t=[_detector(stage,a*v,b*v,w*v) for stage in e['settings']]
    return float(np.mean(s*t*accept))


def predict(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    s=setup((.7,1.53),(-.33,.53),.87,.74,[probe((.78,-.68),.21,.31)])
    p=s['probes'][0]
    twice=dict(s,probes=[p,p])
    tighter=dict(s,probes=[dict(p,width=p['width']/np.sqrt(2))])
    x,y=[_detector(k,np.array([.41,3.8]),np.array([.82,1.4]),np.array([.23,3.])) for k in (twice,tighter)]
    assert np.max(np.abs(x-y))<3e-14
    zero=experiment(total_band=[.47,3.63])
    A=np.pi*g*zero['scale']/4
    exact=gammainc(.5,A/.47)-gammainc(.5,A/3.63)
    computed=_one(zero,g)
    assert abs(exact-computed)<1e-5
    errors=[abs(_one(x,g)-_one(x,g,18,452447)) for rows in hidden_inputs().values() for x in rows[::6]]
    assert max(errors)<3e-5
    return dict(repeated_probe_identity_error=float(np.max(np.abs(x-y))),full_compliance_probability=exact,
                selected_compliance_probability=computed,maximum_independent_refinement=max(errors))
