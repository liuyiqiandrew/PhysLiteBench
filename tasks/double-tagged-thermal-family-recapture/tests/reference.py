from itertools import product

import numpy as np
from scipy.special import roots_jacobi

PARAMETER='gain'
TRUE_PARAMETER=1.143
CALIBRATION_SEED=911634503
NOISE_FRACTION=.0037


def setup(**change):
    return dict(observable='family_record',ratios=[.19,.42],variances=[.79,1.03],beta=2.24,
                weights=[[.74,1.15,.69,.84,.48],[1.32,.68,1.19,.76,.73]],
                reads=[-1,-1],initial_read='any',relation='site',probe=[.38,.29]) | change


def calibration_inputs():
    return [dict(observable='warm_energy',variances=[.51+.7*(i+.42)/52,.63+.51*((7*i)%52+.42)/52],
                 beta=.086+.230*((9*i)%52+.49)/52) for i in range(52)]


def hidden_inputs():
    groups={'original_two_tag_posterior':[],'actual_selected_family_and_site':[],
            'reference_bands_and_conditional_probe':[]}
    for i in range(13):
        j=i%4
        base=dict(ratios=[.145+.008*i,.33+.014*i],variances=[.53+.055*i,1.21-.049*i],
                  beta=1.85+.062*i,
                  weights=[[.32+.106*i,1.59-.091*i,.47+.091*i,1.45-.078*i,.42+.08*i],
                           [1.56-.088*i,.37+.104*i,1.44-.073*i,.42+.088*i,1.36-.06*i]])
        groups['original_two_tag_posterior'].append(setup(**base,relation=['any','site','any','family'][j],
            initial_read=['same','different','different','different'][j],
            reads=[[-1,-1],[0,1],[-1,-1],[1,2]][j],probe=[None,None,[.31,.16],None][j]))
        groups['actual_selected_family_and_site'].append(setup(**base,relation=['site','family','site','site'][j],
            initial_read=['different','any','same','different'][j],reads=[[2,2],[3,3],[2,2],[3,3]][j],
            probe=[None,[.37,.27],[.18,.31],None][j]))
        groups['reference_bands_and_conditional_probe'].append(setup(**base,
            relation=['different_families','site','family','any'][j],
            initial_read=['any','different','any','same'][j],reads=[[-1,4],[4,4],[0,-1],[-1,1]][j],
            probe=[.18+.056*i,.19+.024*i]))
    return groups


def _beta(a,b):
    x,w=roots_jacobi(54,b-1,a-1)
    return (x+1)/2,w/w.sum()


def _component(e,a,b,diff):
    t,w=_beta(2-a,a)
    K=2*b-a if diff else b-a
    if diff:
        x,r=_beta(1-b,1-b+K)
        y,s=_beta(1-b,K)
        w=w[:,None,None]*r[None,:,None]*s[None,None,:]
        F=t[:,None,None]
        A=F*x[None,:,None]
        B=F*(1-x[None,:,None])*y[None,None,:]
    else:
        x,r=_beta(2-b,K)
        F=t[:,None]
        w=w[:,None]*r
        A=F*x
        B=np.zeros_like(A)
    rem=F-A-B
    mass=(A,B,rem,1-F,1.)
    choices=[]
    for vector,read in zip(e['weights'],e['reads']):
        coeff=[q*z for q,z in zip(vector,mass)]
        den=sum(coeff)
        choices.append([x/den if read in (-1,j) else 0. for j,x in enumerate(coeff)])
    val=0.
    for i,j in product(range(5),repeat=2):
        c=choices[0][i]*choices[1][j]
        if e['relation']=='site':
            if i!=j:
                continue
            h=[1.,1.,(1-b)/(1+K),(1-b)/(1+a),1.][i]
        elif e['relation']=='any':
            h=1.
        else:
            match=float(i<3 and j<3 or i==j==4)
            if i==j==3:
                match=(1-a)/(1+a)
            h=match if e['relation']=='family' else 1-match
        val=val+c*h
    if e['probe'] is not None:
        μ,σ=e['probe']
        val=val*np.exp(-((A+B-μ)/σ)**2/2)
    return np.sum(val*w)


def _check(e,g):
    A,B=np.sqrt(2*np.array(e['ratios']))/(g*e['beta'])
    m=(1-B)/(1-A)
    v=0.
    if e['initial_read']!='different':
        v+=m*_component(e,A,B,False)
    if e['initial_read']!='same':
        v+=(1-m)*_component(e,A,B,True)
    return v


def predict(inputs,gain):
    return np.array([-gain**2*e['beta']*sum(e['variances']) if e['observable']=='warm_energy' else _check(e,gain)
                     for e in inputs])


def checks():
    equal=setup(probe=None,weights=[[1.]*5,[1.]*5],relation='site',reads=[4,4])
    assert abs(_check(equal,TRUE_PARAMETER)-.25)<8e-13
    e=setup(probe=None,relation='any',reads=[-1,-1],initial_read='different')
    a,b=np.sqrt(2*np.array(e['ratios']))/(TRUE_PARAMETER*e['beta'])
    d=(b-a)/(1-a)
    assert abs(_check(e,TRUE_PARAMETER)-d)<8e-13
    x,w=_beta(1-b,1-b+2*b-a)
    y,z=_beta(1-b,2*b-a)
    first=x@w
    second=((1-x)@w)*(y@z)
    assert abs(first-second)<2e-12
    return dict(two_original_draws_share_family=1-a,initial_different_given_family=d,
                both_final_slots_read_fixed_reference=.25,
                conditioned_bivariate_tag_shares=[first,second])

