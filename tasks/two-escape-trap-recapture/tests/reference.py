from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import betaincinv,gammainc,gammaincc,gammainccinv,gammaincinv
from scipy.stats import qmc

PARAMETER='gain'
TRUE_PARAMETER=1.103
CALIBRATION_SEED=25931723
NOISE_FRACTION=.0037


def experiment(**kw):
    e=dict(observable='renewal_record',ratio=.54,variance=.83,attempt_rates=[.53,.91,.68],stop_rate=.89,
           target='any',total_band=None,fraction_probe=None)
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='reference_clock',drive=round(float(v),12)) for v in np.linspace(.271,1.637,50)]


def hidden_inputs():
    a=[experiment(target=t,ratio=r,variance=v,stop_rate=s,attempt_rates=rates,fraction_probe=dict(center=c,width=w))
       for r,v,s,rates,c,w in ((.37,.61,.31,[.43,1.43,.31],.48,.33),(.71,1.22,1.62,[.60,.27,1.49],.61,.18),
                             (.51,.87,.95,[1.31,.67,.42],.14,.25),(.65,.97,.57,[.29,1.41,1.52],.82,.27),
                             (.42,1.16,1.49,[1.51,.32,.38],.73,.19))
       for t in ('initial','new','any')]
    b=[experiment(target=t,total_band=band,ratio=r,variance=v,attempt_rates=rates,stop_rate=s,
                  fraction_probe=None if c is None else dict(center=c,width=w))
       for band,r,v,rates,s,c,w in (([.25,.77],.53,.64,[.82,.37,.31],.58,None,None),
                                ([.58,2.76],.68,1.17,[1.28,.54,.85],.76,.31,.19),
                                ([3.76,12.9],.38,.81,[1.46,1.19,.24],.35,.73,.32),
                                ([.24,.62],.72,1.02,[.51,.48,.73],1.37,.16,.22),
                                ([9.31,19.2],.56,.61,[.33,1.43,.92],1.09,.88,.19))
       for t in ('initial','new','any')]
    c=[experiment(target=t,total_band=[.33,5.2],ratio=.59,variance=.88,
                  attempt_rates=a,stop_rate=s,fraction_probe=dict(center=p,width=w))
       for a,s,p,w in (([1.44,.31,1.31],.64,.22,.24),([.31,1.44,1.31],.64,.22,.24),
                       ([.89,.56,.26],1.51,.79,.21),([.89,.56,1.52],1.51,.79,.21))
       for t in ('initial','new')]
    return dict(revisit_or_unvisited_trap=a,realized_mass_and_clock_bands=b,ordered_escape_clocks=c)


@lru_cache(maxsize=16)
def _points(k,power,seed):
    data=qmc.Sobol(k+1,scramble=True,seed=seed).random_base2(power).T
    probability=betaincinv(.5,(np.arange(k)+1)[:,None]/2,data[:k])
    rest=np.cumprod(1-probability,axis=0)
    selected=np.r_[np.ones_like(rest[:1]),rest[:-1]]*probability
    return selected,rest[-1],data[k]


def _radius(e,scale,shape,q):
    if e['total_band'] is None:
        return gammaincinv(shape,q),1.
    a,b=e['total_band']
    lo,hi=scale/b,scale/a
    tail=lo>1.
    lo_p=np.where(tail,gammaincc(shape,hi),gammainc(shape,lo))
    hi_p=np.where(tail,gammaincc(shape,lo),gammainc(shape,hi))
    w=hi_p-lo_p
    point=np.maximum(np.finfo(float).tiny,np.minimum(np.nextafter(1.,0.),lo_p+q*w))
    return np.where(tail,gammainccinv(shape,point),gammaincinv(shape,point)),w


def _times(e,g,initial,intermediate,final):
    rates=g*np.asarray(e['attempt_rates'])
    stop=e['stop_rate']
    exact_first=1/(1+stop*initial/rates[0])
    exact_second=1/(1+stop*intermediate/rates[1])
    exact_last=1/(1+rates[2]/(stop*final))
    return exact_first*exact_second*exact_last


def _branch(e,g,k,power,seed):
    selected,rest,q=_points(k,power,seed+k)
    shape=(k+1)/2
    constant=1/(16*e['ratio']*e['variance'])
    scale=constant/rest
    radius,w=_radius(e,scale,shape,q)
    fit=selected*(scale/radius)
    w0,w1=fit[:2]
    portion=selected[0] if k==2 else selected[2]
    transition=(selected[0] if k==2 else selected[2]+rest)/(1-selected[1])
    detector=e['fraction_probe']
    multiplier=1. if detector is None else np.exp(-((portion-detector['center'])/detector['width'])**2/2)
    return float(np.mean(transition*multiplier*_times(e,g,w0,w1,fit[0] if k==2 else fit[2])*w))


def _answer(e,g,power=16,seed=392357):
    if e['observable']=='reference_clock':
        return g*e['drive']
    options={'initial':(2,),'new':(3,),'any':(2,3)}[e['target']]
    return sum(_branch(e,g,k,power,seed) for k in options)


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=experiment(total_band=[.33,2.64])
    A=1/(16*e['ratio']*e['variance'])
    exact=gammainc(.5,A/e['total_band'][0])-gammainc(.5,A/e['total_band'][1])
    mass=[]
    for k in (2,3):
        selected,rest,q=_points(k,17,548193+k)
        _,prob=_radius(e,A/rest,(k+1)/2,q)
        mass.append(float(np.mean(prob)))
    assert max(abs(x-exact) for x in mass)<2e-5
    w=np.array([1.1,.39,.67,2.12])
    total=w.sum()
    strict=0.
    tree=0.
    for i,j in product(range(len(w)),repeat=2):
        if i==j:
            continue
        p=w[i]/total*w[j]/(total-w[i])
        for t in range(len(w)):
            if t!=j:
                strict+=p*w[t]/(total-w[j])*_times(e,g,w[i],w[j],w[t])
        tree+=p*w[i]/(total-w[j])*_times(e,g,w[i],w[j],w[i])
        remain=total-w[i]-w[j]
        new=sum(w[k]/remain*_times(e,g,w[i],w[j],w[k]) for k in range(len(w)) if k not in (i,j))
        tree+=p*remain/(total-w[j])*new
    assert abs(tree-strict)<2e-15
    errors=[abs(_answer(p,g)-_answer(p,g,18,985719)) for rows in hidden_inputs().values() for p in rows[::5]]
    assert max(errors)<2e-5
    return dict(independent_half_stable_total_band=exact,selected_mass_marginals=mass,
                literal_finite_path_sum_error=abs(tree-strict),maximum_numerical_refinement=max(errors))
