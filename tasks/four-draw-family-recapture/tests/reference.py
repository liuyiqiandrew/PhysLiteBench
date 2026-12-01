from functools import lru_cache
from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma,gammainc,gammaincc,gammainccinv,gammaincinv,hyperu,roots_jacobi,roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.092
CALIBRATION_SEED=25300719
NOISE_FRACTION=.0037


def setting(read=-1,shifts=(.31,-.48)):
    return dict(read=read,shifts=list(shifts))


def experiment(s=None,t=None,**kw):
    e=dict(observable='family_record',base_ratio=.58,parent_power=.27,variances=[.73,1.12,.84],offsets=[-.21,.32],
           prepare_reads=[-1,-1],settings=[s or setting(),t or setting(shifts=(-.45,.38))],pattern='any',
           share_probe=None,total_band=None)
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='warm_energy',variance=round(float(v),12),inverse_temperature=round(float(b),12))
            for v in np.linspace(.598,1.204,8) for b in np.linspace(.09,.327,9)]


def hidden_inputs():
    a=[experiment(setting(shifts=(0.,0.)),setting(shifts=(0.,0.)),parent_power=x,pattern=p)
       for x in (.16,.29,.359) for p in ('any','first_pair','last_pair','all_four','separate_pairs')]
    b=[experiment(setting(read=k,shifts=(.48,-.51)),setting(read=l,shifts=(-.49,.52)),
                  prepare_reads=[i,j],total_band=band,share_probe=dict(center=sh,width=w),pattern=t,
                  variances=v,offsets=o)
       for band,sh,w,v,o in (([.28,1.27],.42,.21,[.67,.82,1.18],[-.34,.36]),
                            ([3.53,19.7],.66,.31,[.91,1.19,.63],[.41,-.39]))
       for i,j,k,l,t in ((-1,-1,-1,-1,'all_four'),(-1,-1,-1,-1,'separate_pairs'),(0,0,1,1,'separate_pairs'),
                         (0,0,1,1,'all_four'),(1,1,1,-1,'first_pair'),(0,1,0,0,'last_pair'),
                         (-1,0,1,-1,'any'),(-1,-1,-1,-1,'first_pair'))]
    c=[experiment(setting(read=i,shifts=(.42,-.45)),setting(read=j,shifts=(-.43,.48)),prepare_reads=[k,k],
                  share_probe=dict(center=h,width=w),total_band=b,base_ratio=r,pattern=p,parent_power=a)
       for i,j,k,h,w,b,r,p,a in (
         (-1,0,0,.09,.23,[.26,.57],.69,'separate_pairs',.34),(-1,0,0,.09,.23,[.26,.57],.69,'all_four',.34),
         (1,-1,1,.91,.20,[8.12,27.9],.50,'all_four',.35),(1,-1,1,.91,.20,[8.12,27.9],.50,'separate_pairs',.35),
         (-1,-1,0,.13,.26,None,.67,'all_four',.19),(-1,-1,0,.13,.26,None,.67,'separate_pairs',.19),
         (1,1,-1,.75,.29,[1.19,5.27],.55,'first_pair',.22),(1,1,-1,.75,.29,[1.19,5.27],.55,'last_pair',.22))]
    return dict(hierarchical_repeat_orders=a,bank_selection_and_removal=b,calorimeter_quartic_readouts=c)


@lru_cache(maxsize=25)
def shares(a,n):
    p=.5-a
    with np.errstate(invalid='ignore',divide='ignore'):
        x,w=roots_jacobi(n,0.,2*p-1)
    small=.5*((x+1)/2)**2
    w=w*.5**p*(1-small)**(p-1)/(p*w.sum())
    return np.r_[small,1-small],np.r_[1-small,small],np.r_[w,w]


@lru_cache(maxsize=7)
def rule(n):
    x,w=roots_legendre(n)
    return (x+1)/2,w/2


def _radial(shape,scale,band,n):
    uniform,weights=rule(n)
    if band is None:
        return gammaincinv(shape,uniform[None,:]),weights[None,:]
    lo,hi=scale/band[1],scale/band[0]
    high_tail=lo>=1.
    l=np.where(high_tail,gammaincc(shape,hi),gammainc(shape,lo))
    r=np.where(high_tail,gammaincc(shape,lo),gammainc(shape,hi))
    x=np.maximum(l[:,None]+(r-l)[:,None]*uniform,np.finfo(float).tiny)
    x=np.minimum(x,np.nextafter(1.,0.))
    radius=np.where(high_tail[:,None],gammainccinv(shape,x),gammaincinv(shape,x))
    return radius,(r-l)[:,None]*weights


def _palm(z,k):
    if k=='second':
        return .5*hyperu(1.,.5,z)
    if k=='fourth':
        return 1.875*hyperu(3.,.5,z)
    return .25*np.sqrt(z)*hyperu(2.5,.5,z)


def _one(e,gain,n=101,m=85):
    if e['observable']=='warm_energy':
        return -gain**2*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['base_ratio'])/gain
    a=e['parent_power']
    v=np.asarray(e['variances'][1:])
    A,B=(np.exp(-c*np.asarray(e['offsets']))/(4*np.sqrt(v*e['base_ratio'])))**2
    p,q,w=shares(a,n)
    alpha=A*p+B*q
    extent=A/q+B/p
    radius,rw=_radial(1-a,extent,e['total_band'],m)
    scale=[A*p/alpha,B*q/alpha]
    prob=e['share_probe']
    probe=1. if prob is None else np.exp(-.5*((p-prob['center'])/prob['width'])**2)
    norm=(np.sqrt(A)+np.sqrt(B))**(2*a)*gamma(.5-a)/np.sqrt(np.pi)
    weight=gamma(1-a)*np.sqrt(A*B)/(np.pi*norm)*w*alpha**(a-1)*probe
    reads=[]
    for f in e['prepare_reads']:
        reads.append([q if f in (0,-1) else 0.,p if f in (1,-1) else 0.])
    for s in e['settings']:
        ratio=np.exp(2*c*(s['shifts'][1]-s['shifts'][0]))
        desc=q+ratio*p
        reads.append([q/desc if s['read'] in (0,-1) else 0.,ratio*p/desc if s['read'] in (1,-1) else 0.])

    condition=e['pattern']
    if condition=='all_four':
        values=_palm(np.array(scale)[:,:,None]*radius,'fourth')
    elif condition=='separate_pairs':
        z=np.array(scale)[:,:,None]*radius
        second=_palm(z,'second')
        values=_palm(z,'distinct')
    elif condition!='any':
        values=_palm(np.array(scale)[:,:,None]*radius,'second')
    out=0.
    for i,j,k,l in product((0,1),repeat=4):
        x=reads[0][i]*reads[1][j]*reads[2][k]*reads[3][l]
        if not np.any(x):
            continue
        if condition=='any':
            keep=1.
        elif condition=='first_pair':
            keep=values[i] if i==j else 0.
        elif condition=='last_pair':
            keep=values[k] if k==l else 0.
        elif condition=='all_four':
            keep=values[i] if i==j==k==l else 0.
        else:
            keep=(values[i] if i==k else second[0]*second[1]) if i==j and k==l else 0.
        out=out+np.asarray(x)[...,None]*keep
    return float((1-a)*(weight @ np.sum(np.broadcast_to(out,(len(p),m))*rw,axis=1)))


def predict(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    f=setting(shifts=(0.,0.))
    a=.33
    e=experiment(f,f,parent_power=a)
    targets=[1-a,.5,.5,1.875/((2-a)*(3-a)),.25*(.5-a)/((2-a)*(3-a))]
    predictions=[_one(dict(e,pattern=p),g) for p in ('any','first_pair','last_pair','all_four','separate_pairs')]
    assert max(abs(x-y) for x,y in zip(targets,predictions))<3e-6
    palm_err=[]
    for z in (.0001,.062,1.8,22.):
        positive_q=quad(lambda t:(1-t*t)**1.5*np.exp(-z*(t**(-2)-1)),0.,1.,epsabs=1e-12)[0]
        q=.5*np.sqrt(z)/gamma(2.5)*positive_q
        palm_err.append(float(abs(_palm(z,'distinct')-q)))
    assert max(palm_err)<2e-10
    corner=experiment(setting(read=1,shifts=(.53,-.53)),setting(read=1,shifts=(-.53,.53)),
                      parent_power=.36,base_ratio=.7,variances=[.59,1.21,.59],offsets=[-.41,.41],
                      total_band=[11.,31.],share_probe=dict(center=.97,width=.19),pattern='separate_pairs')
    errors=[]
    for e in [corner,dict(corner,total_band=[.23,.44],pattern='any'),dict(corner,total_band=None,pattern='all_four')]:
        g0=.69
        errors.append(float(abs(_one(e,g0)-_one(e,g0,143,113))))
    assert max(errors)<1.2e-5
    return dict(unrestricted_hierarchy_theory=targets,unrestricted_hierarchy_predictions=predictions,
                pair_distinct_positive_integral_error=max(palm_err),supported_refinement_errors=errors)
