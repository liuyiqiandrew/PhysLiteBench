from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.special import roots_jacobi

PARAMETER='gain'
TRUE_PARAMETER=1.147
CALIBRATION_SEED=490159666
NOISE_FRACTION=.004


def setup(**kw):
    return dict(observable='branch_record',ratios=[.16,.283,.495],variances=[.85,.99,.72],beta=2.31,
                weights=[[.71,1.38,.61,.96,1.22,.92,.68],[1.21,.81,1.37,.71,.53,1.25,.94]],
                reads=[-1,-1],relation='site',probe=None)|kw


def calibration_inputs():
    return [dict(observable='warm_energy',beta=.087+.228*(i+.45)/53,
                 variances=[.56+.021*(i%26),.64+.017*((i*7)%29),.55+.023*((i*5)%26)]) for i in range(53)]


def hidden_inputs():
    groups={'first_and_third_tag_posteriors':[],'site_branch_and_family_recurrence':[],
            'root_and_branch_mass_contrast':[]}
    for i in range(13):
        j=i%4
        e=setup(ratios=[.124+.0049*i,.256+.0061*i,.443+.0084*i],beta=1.97+.049*i,
                weights=[[.49+.049*i,1.42-.044*i,.61+.032*i,.85+.045*i,.88-.033*i,.69+.047*i,.96+.033*i],
                         [1.37-.039*i,.58+.034*i,1.37-.029*i,.54+.044*i,.64+.046*i,1.27-.025*i,1.03-.041*i]])
        groups['first_and_third_tag_posteriors'].append(e|dict(
            reads=[[0,2],[1,-1],[0,0],[3,-1]][j],relation=['different_branches','any','site','branch'][j],
            probe=[-.32+.055*i,.29]))
        groups['site_branch_and_family_recurrence'].append(e|dict(
            reads=[[1,1],[3,3],[4,4],[5,5]][j],relation=['site','site','branch','family'][j],
            probe=None))
        groups['root_and_branch_mass_contrast'].append(e|dict(
            reads=[[-1,-1],[5,5],[4,-1],[-1,2]][j],
            relation=['different_branches','site','family','different_branches'][j],
            probe=[.39-.034*i,.18+.026*i]))
    return groups


def _beta(n,p,q):
    x,w=roots_jacobi(n,q-1,p-1)
    return (1+x)/2,w/w.sum()


@lru_cache(maxsize=8)
def _tree(a,b,c,n):
    sets=[_beta(n,x,y) for x,y in [(3-a,a),(2-b,1+b-a),(1-b,2*b-a),(2-c,c-b),(1-c,c-b)]]
    F,B0,B1,X,Y=[k.ravel() for k in np.meshgrid(*(s[0] for s in sets),indexing='ij')]
    weights=sets[0][1]
    for _,w in sets[1:]:
        weights=np.multiply.outer(weights,w)
    B1=(1-B0)*B1
    A,B=F*B0,F*B1
    raw=np.stack([A*X,A*(1-X),B*Y,B*(1-Y),F*(1-B0-B1),1-F,np.ones(len(F))])
    return raw,weights.ravel(),A-B


def _result(e,g,n=11):
    a,b,c=[sqrt(2*r)/(g*e['beta']) for r in e['ratios']]
    mass,W,difference=_tree(a,b,c,n)
    px,qx=(mass*np.asarray(r)[:,None] for r in e['weights'])
    norm=px.sum(axis=0)*qx.sum(axis=0)
    for read,slot in zip(e['reads'],[px,qx]):
        if read>=0:
            slot[np.arange(7)!=read]=0.
    v=px.sum(axis=0)*qx.sum(axis=0)
    diag=px*qx
    name=e['relation']
    if name=='site':
        f=(1-c)/(1+c-b)
        v=np.array([1.,f,1.,f,(1-c)/(1+2*b-a),(1-c)/(1+a),1.]) @ diag
    if name in ('branch','different_branches'):
        same=(px[:2].sum(axis=0)*qx[:2].sum(axis=0)+px[2:4].sum(axis=0)*qx[2:4].sum(axis=0)+
              (1-b)/(1+2*b-a)*diag[4]+(1-b)/(1+a)*diag[5]+diag[6])
        v=same if name=='branch' else v-same
    if name=='family':
        v=px[:5].sum(axis=0)*qx[:5].sum(axis=0)+(1-a)/(1+a)*diag[5]+diag[6]
    if e['probe'] is not None:
        m,s=e['probe']
        v=v*np.exp(-((difference-m)/s)**2/2)
    return (v/norm) @ W


def predict(inputs,g):
    return np.array([-g*g*e['beta']*sum(e['variances']) if e['observable']=='warm_energy' else _result(e,g)
                     for e in inputs])


def checks():
    e=setup(weights=[[.8]*7,[.8]*7],reads=[5,5])
    a,b,c=[sqrt(2*r)/(TRUE_PARAMETER*e['beta']) for r in e['ratios']]
    prepared=a*(a+1)/12/4
    expected=prepared*np.array([(1-c)/(1+a),(1-b)/(1+a),(1-a)/(1+a)])
    native=np.array([_result(e|dict(relation=r),TRUE_PARAMETER) for r in ['site','branch','family']])
    assert max(abs(expected-native))<3e-14,(expected,native)
    v=setup(probe=[.63,.169],relation='different_branches',reads=[1,2])
    approx,fine=[_result(v,TRUE_PARAMETER,n=k) for k in [11,16]]
    assert abs(approx-fine)<2e-6,(approx,fine)
    return dict(untagged_family_moments=native.tolist(),exact_moments=expected.tolist(),
                independent_mesh_refinement=[approx,fine])
