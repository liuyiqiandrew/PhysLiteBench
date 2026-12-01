from functools import lru_cache

import numpy as np
from scipy.special import erfinv
from scipy.stats import qmc

PARAMETER='gain'
TRUE_PARAMETER=1.119
CALIBRATION_SEED=25692109
NOISE_FRACTION=.0037


def controls(port=0,series=(.21,.74,.46),temp=(1.24,.62,1.57),factor=None):
    e=dict(port=port,series=list(series),temperatures=list(temp))
    if factor is not None:
        e['tag_factor']=factor
    return e


def experiment(u=None,v=None,**kw):
    e=dict(observable='noise_record',scales=[.69,.95,1.14],arm_read=-1,tag_band=None,total_band=None,component='all',
           preparation=controls(),settings=[u or controls(1,(.32,1.43,.51),(.77,1.68,1.25),.24),
                                            v or controls(2,(.86,.33,1.03),(1.59,.49,.87),1.71)])
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='reference_resistance',drive=round(float(x),12)) for x in np.linspace(.222,1.677,54)]


def hidden_inputs():
    a=[experiment(controls(a,(.23,.89,1.3),(.84,1.68,.69),u),
                  controls(b,(.92,.43,.24),(1.26,.47,1.72),v),component=c)
       for a,b,u,v in ((0,1,.31,1.73),(0,2,1.62,.24),(1,1,.21,1.82),(2,0,.41,1.74))
       for c in ('tagged','untagged','all')]
    b=[experiment(controls(1,(.46,1.53,.28),(.54,1.76,.66),.21),
                  controls(0,(1.05,.29,.77),(1.58,.69,1.28),1.81),
                  preparation=controls(1,(.29,.16,1.33),(.68,1.75,.58)),
                  tag_band=f,total_band=t,arm_read=r,component=c)
       for f,t,r in (([.71,1.],[.33,2.55],1),([.08,.37],[.31,2.51],1),([.57,.89],[4.22,18.3],0),
                     ([.24,.48],[6.53,20.6],-1),([.27,.92],[.58,5.23],2),([.82,1.],[2.62,7.17],-1))
       for c in ('tagged','all')]
    c=[experiment(controls(2,(.26,1.46,.31),(.54,1.75,.82),.20),
                  controls(2,(1.09,.31,.81),(1.65,.54,1.47),1.81),
                  preparation=controls(p,(.67,.18,.56),(1.58,.49,1.19)),scales=scale,
                  tag_band=f,total_band=t,arm_read=r,component=component)
       for p,scale,f,t,r in ((2,[.55,1.28,.77],[.23,.79],None,2),(0,[1.21,.43,1.02],None,[.31,2.42],-1),
                             (1,[.48,.94,1.22],[.76,.95],None,1),(2,[1.27,.68,.44],[.07,.31],[.31,2.44],0))
       for component in ('tagged','untagged','all')]
    return dict(signed_replayed_ports=a,original_selected_resistance_bands=b,paired_gated_noise_amplitudes=c)


@lru_cache(maxsize=12)
def _sample(power,seed):
    return qmc.Sobol(4,scramble=True,seed=seed).random_base2(power).T


def _fluxes(control,R):
    res=np.asarray(R)+np.asarray(control['series'])[:,None]
    cond=1/res
    a,b,c=cond
    opening=control['port']
    source=np.zeros(3)
    source[opening]=1.
    source[(opening+1)%3]=-1.
    divisor=a*b+b*c+c*a
    x=((a+b)*source[0]+a*source[1])/divisor
    y=(a*source[0]+(a+c)*source[1])/divisor
    return np.array([a*(x-y),b*y,-c*x])


def _path(e,arm,base,fraction):
    prep=e['preparation']
    tagged=base[arm]*fraction
    start=_fluxes(prep,base)
    variance=start*start*base*np.asarray(prep['temperatures'])[:,None]
    contribution=variance[arm]/variance.sum(axis=0)
    left=e['settings'][0]
    right=e['settings'][1]
    left_base=base.copy()
    right_base=base.copy()
    left_base[arm]+=(left['tag_factor']-1)*tagged
    right_base[arm]+=(right['tag_factor']-1)*tagged
    currents=[_fluxes(left,left_base),_fluxes(right,right_base)]
    a,b=[np.sqrt(s['temperatures'])[:,None]*j for s,j in zip((left,right),currents)]
    auto0=np.sum(a*a*left_base,axis=0)
    auto1=np.sum(b*b*right_base,axis=0)
    cov=0.
    if e['component'] in ('untagged','all'):
        rem=base.copy()
        rem[arm]*=1-fraction
        cov+=np.sum(a*b*rem,axis=0)
    if e['component'] in ('tagged','all'):
        cov+=a[arm]*b[arm]*tagged*np.sqrt(left['tag_factor']*right['tag_factor'])
    return contribution*cov/np.sqrt(auto0*auto1)


def _record(e,g,power=16,seed=731249):
    if e['observable']=='reference_resistance':
        return g*e['drive']
    s=e['tag_band']
    lo,hi=(0.,1.) if s is None else 2/np.pi*np.arcsin(np.sqrt(s))
    u,z,t,v=_sample(power,seed)
    q=np.sin((lo+(hi-lo)*u)*np.pi/2)**2
    others=[erfinv(t)**2,erfinv(v)**2]
    A=np.pi*g*np.asarray(e['scales'])/4
    target=e['arm_read']
    result=0.
    for arm in range(3) if target==-1 else [target]:
        threshold=A[arm]/(1-q)
        if e['total_band'] is None:
            use=-np.log1p(-z)
            size=1.
        else:
            h,k=e['total_band']
            low=threshold/k
            width=threshold/h-low
            diff=-np.expm1(-width)
            size=np.exp(-low)*diff
            use=low-np.log1p(-z*diff)
        other=iter(others)
        base=np.array([threshold/use if i==arm else A[i]/next(other) for i in range(3)])
        result+=np.mean(_path(e,arm,base,q)*size)
    return float((hi-lo)*result)


def predict(inputs,gain):
    return np.array([_record(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=experiment(controls(0,(.22,)*3,(1.1,)*3,1.),controls(1,(.22,)*3,(1.1,)*3,1.),
                 preparation=controls(2,(.22,)*3,(1.1,)*3),component='all')
    cols=[float(_path(e,a,np.ones((3,1)),np.array([.37]))[0]) for a in range(3)]
    assert abs(sum(cols)+.5)<3e-13
    s=controls(1,(.24,.61,.49),(.72,1.63,1.21),.47)
    norm=_record(experiment(s,s),g)
    assert abs(norm-1)<7e-5
    p=hidden_inputs()
    err=[]
    for rows in p.values():
        for trial in rows[::5]:
            err.append(abs(_record(trial,g,16,731249)-_record(trial,g,18,972992)))
    assert max(err)<5e-5
    e=p['original_selected_resistance_bands'][1]
    components=[_record(dict(e,component=k),g) for k in ('untagged','tagged','all')]
    assert abs(sum(components[:2])-components[2])<2e-14
    return dict(equal_triangle_cross_correlation=sum(cols),replayed_identical_detector_total=norm,
                maximum_independent_sobol_refinement=max(err),covariance_components=components)
