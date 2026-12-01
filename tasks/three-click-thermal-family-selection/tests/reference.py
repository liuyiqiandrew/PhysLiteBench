from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import betaincinv
from scipy.stats import qmc

PARAMETER='gain'
TRUE_PARAMETER=1.145
CALIBRATION_SEED=665739271
NOISE_FRACTION=.0037


def setup(**change):
    return dict(observable='three_click_record',ratios=[.19,.42],variances=[.82,1.11],beta=2.21,
                weights=[[.71,1.34,.62,1.12,.84,.53],[1.36,.57,1.21,.82,1.38,.61]],
                reads=[-1,-1],relation='site',probe=[.28,.31]) | change


def calibration_inputs():
    return [dict(observable='warm_energy',variances=[.53+.68*(i+.43)/52,.62+.53*((3*i)%52+.36)/52],
                 beta=.089+.229*((11*i)%52+.42)/52) for i in range(52)]


def hidden_inputs():
    g={'ordered_three_click_posterior':[],'remote_family_memory':[],
       'tagged_family_contrast_and_reference':[]}
    for i in range(13):
        j=i%4
        b=dict(ratios=[.151+.0078*i,.331+.0148*i],variances=[.55+.054*i,1.19-.047*i],
               beta=1.85+.061*i,
               weights=[[.35+.109*i,1.62-.092*i,.49+.091*i,1.31-.076*i,.41+.103*i,1.49-.091*i],
                        [1.58-.088*i,.44+.095*i,1.37-.071*i,.38+.104*i,1.53-.082*i,.47+.081*i]])
        g['ordered_three_click_posterior'].append(setup(**b,relation=['site','any','site','site'][j],
            reads=[[1,1],[0,2],[3,3],[4,4]][j],probe=[None,None,[.42,.22],None][j]))
        g['remote_family_memory'].append(setup(**b,relation=['site','family','different_families','site'][j],
            reads=[[4,4],[4,4],[1,3],[-1,4]][j],
            probe=[None,[.21,.25],[.59,.34],[-.16,.21]][j]))
        g['tagged_family_contrast_and_reference'].append(setup(**b,reads=[[2,2],[0,5],[5,5],[-1,-1]][j],
            relation=['site','different_families','site','family'][j],
            probe=[-.59+.112*i,.18+.026*i]))
    return g


@lru_cache(maxsize=2)
def _grid(n,seed):
    return qmc.Sobol(4,scramble=True,seed=seed).random_base2(n).T


@lru_cache(maxsize=12)
def _conditional(a,b,N,seed):
    rows=_grid(N,seed)
    V=betaincinv(2-a,1+a,rows[0])
    j=betaincinv(1-a,2*a,rows[1])
    x=betaincinv(2-b,b-a,rows[2])
    y=betaincinv(1-b,b-a,rows[3])
    W=(1-V)*j
    return (V*x,V*(1-x),W*y,W*(1-y),1-V-W,np.ones(len(x)))


def _score(e,g,n=18,seed=604397115):
    a,b=np.sqrt(2*np.array(e['ratios']))/(g*e['beta'])
    mass=_conditional(a,b,n,seed)
    report=[]
    for w,read in zip(e['weights'],e['reads']):
        s=[u*v for u,v in zip(mass,w)]
        norm=sum(s)
        report.append([v/norm if read in (-1,j) else 0. for j,v in enumerate(s)])
    V,W=report
    H=0.
    labels=(0,0,1,1,2,3)
    t=(1-b)/(1+b-a)
    for j,k in product(range(6),repeat=2):
        if e['relation']=='site':
            if j!=k:
                continue
            v=[1.,t,1.,t,(1-b)/(1+2*a),1.][j]
        elif e['relation']=='any':
            v=1.
        else:
            v=float(labels[j]==labels[k])
            if j==k==4:
                v=(1-a)/(1+2*a)
            if e['relation']=='different_families':
                v=1-v
        H=H+V[j]*W[k]*v
    if e['probe'] is not None:
        c,d=e['probe']
        u=mass[0]+mass[1]-mass[2]-mass[3]
        H=H*np.exp(-((u-c)/d)**2/2)
    return np.mean(H)


def predict(inputs,gain):
    return np.array([-gain**2*e['beta']*sum(e['variances']) if e['observable']=='warm_energy' else _score(e,gain)
                     for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=setup(weights=[[1.]*6,[1.]*6],probe=None,relation='site',reads=[5,5])
    assert abs(_score(e,g)-.25)<1e-13
    a,b=np.sqrt(2*np.array(e['ratios']))/(g*e['beta'])
    r=_conditional(a,b,18,604397115)
    gap=np.array(r[:2]).sum(axis=0)-np.array(r[2:4]).sum(axis=0)
    assert abs(gap.mean()-1/3)<3e-6
    witnesses=[setup(),setup(reads=[1,1],probe=[.18,.19]),setup(reads=[0,2],relation='different_families')]
    target=predict(witnesses,g)
    refined=np.array([_score(e,g,19,455309617) for e in witnesses])
    assert max(abs(target-refined))<1e-5,(target,refined)
    return dict(exact_reference_pair=.25,mean_family_contrast=gap.mean(),
                unconditional_three_click_probability=a*(1-b)/2,
                independent_scrambles=[target.tolist(),refined.tolist()])

