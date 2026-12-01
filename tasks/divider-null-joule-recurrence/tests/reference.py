from functools import lru_cache
from itertools import product
from math import atan, log, pi, sqrt, tan

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, roots_legendre

PARAMETER = 'gain'
TRUE_PARAMETER = 1.089
CALIBRATION_SEED = 29081124
NOISE_FRACTION = .0037


def setting(v=(.63,1.21),read=-1):
    return dict(voltages=list(v),read=read)


def shot(a=None,b=None,**kwargs):
    fields = dict(observable='null_record',scales=[.53,1.17,.92,.74],
                  backgrounds=[.48,.91,1.14,.34],mode='absolute',region='any',
                  short_bands=[None,None],relation='any',normalization='conditional')
    return dict(settings=[a or setting(),b or setting((1.39,.59))],**{**fields,**kwargs})


def calibration_inputs():
    return [dict(observable='reference_drop',drive=round(.257+1.413*(i+.29)/54,12)) for i in range(54)]


def hidden_inputs():
    endpoint,power,finite = [],[],[]
    mode = ('absolute','relative_output','relative_complement')
    for i in range(12):
        bank = int(i%3==1)
        endpoint.append(shot(setting((.51+.059*i,1.48-.052*i),2+bank),setting((.42+.063*i,1.43-.057*i)),
                             mode=mode[i%3],region=('any','high','low')[(i//3)%3],
                             scales=[.44+.059*i,1.25-.046*i,.65+.05*i,1.16-.041*i],
                             backgrounds=[1.29-.073*i,.31+.084*i,.28+.085*i,1.13-.064*i],
                             relation=('any','same_resistor','different_resistor')[(i//2)%3],
                             normalization=('conditional','scaled')[i%2]))
        power.append(shot(setting((1.37-.065*i,.46+.053*i),(-1,0,2)[i%3]),
                          setting((.53+.062*i,1.45-.061*i),(-1,0,2)[(i//3)%3]),
                          mode='relative_complement',short_bands=([None,[.38,1.96]],[None,None],[[.35,2.17],[3.05,13.7]],
                                                                 [[.47,1.28],[.27,.96]])[i%4],
                          relation=('same_resistor','any','different_resistor')[(i//2)%3],
                          scales=[1.17-.058*i,.51+.064*i,.93-.04*i,.45+.068*i]))
    for i in range(12):
        finite.append(shot(setting((.47+.081*i,1.47-.069*i)),setting((1.46-.081*i,.49+.072*i)),
                           mode=mode[(i//4)%3],region=('any','low','high')[i%3],
                           relation=('any','same_arm','different_resistor','same_resistor')[i%4],
                           short_bands=[None if i%2 else [.24+.077*i,1.23+.385*i],
                                        [2.18-.151*i,11.9-.46*i] if i%3 else None],
                           normalization=('scaled','conditional')[i%2]))
    return dict(comparator_endpoint_selection=endpoint,short_arm_load_and_true_joule_weights=power,
                shared_high_resistance_lines=finite)


@lru_cache(None)
def _rule(order):
    x,w = roots_legendre(order)
    return (x+1)/2,w/2


def _spectrum(s,b,gate,order):
    a = pi*s/4
    lo,hi = (0.,45.) if gate is None else (a/gate[1],a/gate[0])
    cuts = sorted({lo,hi,*(x for x in (0.,.02,.11,.38,.89,2.2,5.4,11.8,25.) if lo<x<hi)})
    v,w = _rule(order)
    lengths = np.diff(cuts)[:,None]
    z = (np.asarray(cuts[:-1])[:,None]+lengths*v).ravel()
    scale = np.exp(-z)/np.sqrt(pi*(a+b*z))
    return (lengths*w).ravel()*scale, np.log(a+b*z)-np.log(z)


def _branch(e,g,level,conditional_total,order):
    mode = e['mode']
    trans = {'absolute':(1.,1.), 'relative_output':(0.,2.), 'relative_complement':(2.,0.)}[mode][level]
    if not trans or (not conditional_total and e['region'] not in ('any',('low','high')[level])):
        return 0.
    s = g*np.asarray(e['scales'])
    pair = (level,level+2)
    other = (1-level,3-level)
    bands = [None,None] if conditional_total else e['short_bands']
    (a,A),(b,B) = [_spectrum(s[i],e['backgrounds'][i],bd,order) for i,bd in zip(other,bands)]
    pre = trans*sqrt(s[pair[0]]*s[pair[1]])/4
    if conditional_total:
        return pre*a.sum()*b.sum()
    v = B[None,:]-A[:,None]
    masks,branches = [],[]
    for phase in e['settings']:
        u,q = phase['voltages']
        bias = 2*log(u/q)+v
        branches.append([expit(bias),expit(-bias)])
        masks.append([phase['read'] in (-1,r) for r in pair])
    score = np.zeros_like(v)
    for i,j in product((0,1),repeat=2):
        relation = e['relation']
        ok = relation=='any' or (i==j and relation.startswith('same')) or (i!=j and relation=='different_resistor')
        if ok and masks[0][i] and masks[1][j]:
            score += branches[0][i]*branches[1][j]
    return pre*(a@score@b)


def _answer(e,g,order=13):
    if e['observable']=='reference_drop':
        return g*e['drive']
    out = sum(_branch(e,g,k,False,order) for k in (0,1))
    if e['normalization']=='conditional':
        out /= sum(_branch(e,g,k,True,order) for k in (0,1))
    return out


def _unloaded(eps,s,mode):
    s = list(s)
    if mode=='relative_complement':
        s = [s[1],s[0],s[3],s[2]]
    def cdf(p):
        if p<=0: return 0.
        if p>=1: return 1.
        return (2/pi)*atan(sqrt(s[2]*p/(s[3]*(1-p))))

    def cell(r):
        u = (s[1]/s[0])*tan(pi*r/2)**2
        p = u/(1+u)
        if mode=='absolute':
            lo,hi = p-eps,p+eps
        else:
            ratio = (1+eps)/(1-eps)
            lo,hi = p/ratio,p*ratio
        return cdf(hi)-cdf(lo)

    p = sqrt(eps)
    cuts = sorted({0.,1.,.5,*(x*p for x in (.01,.1,.4,1.,2.,5.,10.)),
                   *(1-x*p for x in (.01,.1,.4,1.,2.,5.,10.))})
    return sum(quad(cell,l,h,epsabs=3e-14,limit=80)[0] for l,h in zip(cuts,cuts[1:]))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g = TRUE_PARAMETER
    e = shot(backgrounds=[0.,0.,0.,0.],normalization='scaled')
    details = {}
    for mode in ('absolute','relative_output','relative_complement'):
        case = {**e,'mode':mode}
        target = _answer(case,g)
        tol = (1e-4,1e-6,1e-8)
        rate = [_unloaded(q,e['scales'],mode)/(2*q) for q in tol]
        slope = (rate[-1]-rate[-2])/log(tol[-2]/tol[-1])
        assert abs(target-slope)<1e-4, (mode,target,rate,slope)
        details[mode] = dict(target=target,finite_log_coefficient=slope)
    s = np.array([1.73,.89])
    u = 1e-5
    v = np.array([.62,1.28])
    large = s*(1-u)/u
    powers = v*v*(large-[.63,.74])/(large+s)**2
    finite = powers[0]/sum(powers)
    expected = (v*v/s)[0]/sum(v*v/s)
    assert abs(finite-expected)<2e-6
    rows = sum(hidden_inputs().values(),[])
    all_reads = abs(_answer(shot(),g)-1.)
    refined = max(abs(_answer(x,g,19)-_answer(x,g)) for x in rows[::4])
    assert refined<5e-7 and all_reads<2e-13
    return dict(exact_finite_unloaded_null=details,finite_fixed_voltage_odds=[finite,expected],
                reciprocal_mass_refinement=refined)
