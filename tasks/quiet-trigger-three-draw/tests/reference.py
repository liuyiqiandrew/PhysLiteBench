from itertools import product
from math import erfc,exp,pi,sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.117
CALIBRATION_SEED=31041791
NOISE_FRACTION=.0037

_N,_W=roots_legendre(38)


def _grid(cuts):
    p=np.asarray(cuts)
    h=np.diff(p)/2
    return ((p[:-1,None]+h[:,None])+(h[:,None]*_N)).ravel(),(h[:,None]*_W).ravel()


_R,_Q=_grid([0.,.21,.48,.72,.89,.965,1.])


def meter(rd='any',a=.74,b=1.23,c=.68):
    return dict(read=rd,tag_drive=a,residue_drive=b,background=c)


def record(settings,pattern='any',**kw):
    return dict(observable='quiet_record',scale=.79,time_band=[.32,1.29],quiet=.77,settings=settings,
                tag_band=None,residue_band=None,pattern=pattern,normalization='conditional')|kw


def calibration_inputs():
    return [dict(observable='reference_rate',drive=round(.27+1.42*(i+.31)/52,12)) for i in range(52)]


def hidden_inputs():
    data=dict(residual_three_draw_partitions=[],quiet_window_sampling_bias=[],same_reference_and_actual_tag=[])
    for i in range(13):
        param=dict(scale=.51+.073*i,time_band=[.19+.067*i,1.29+.082*i],quiet=.18+.129*i)
        s=meter('residue',.43+.086*i,1.49-.081*i,.30+.085*i)
        t=meter('residue',1.49-.086*i,.41+.082*i,1.42-.081*i)
        a=meter('residue',.48+.077*i,.56+.073*i,.38+.079*i)
        band=[.13+.098*i,3.39+.35*i]
        residual=[.16+.071*i,3.12+.32*i]
        data['residual_three_draw_partitions'].append(record([s,t,a],['all_same','only_01','only_02','only_12','distinct'][i%5],
              **param,tag_band=band if i%3==1 else None,residue_band=residual if i%3==2 else None))
        s=meter(['tag','any','residue'][i%3],s['tag_drive'],s['residue_drive'],s['background'])
        t=meter(['any','tag','reference'][i%3],t['tag_drive'],t['residue_drive'],t['background'])
        a=meter(['residue','any','tag'][i%3],a['tag_drive'],a['residue_drive'],a['background'])
        data['quiet_window_sampling_bias'].append(record([s,t,a],['distinct','any','only_02','all_same'][i%4],**param,
              tag_band=band if i%3 else None,residue_band=residual if i%2 else None,normalization='joint' if i%3 else 'conditional'))
        data['same_reference_and_actual_tag'].append(record([meter(['tag','residue','reference'][i%3]),t,meter(['tag','any','reference'][i%3])],
              ['all_same','only_12','only_02','distinct'][i%4],**param,tag_band=band if i%4==1 else None))
    data['residual_three_draw_partitions'].append(record([meter('residue',a=.35,b=1.51,c=.29)]*3,'distinct',
        quiet=1.77,scale=1.41,time_band=[.18,1.79],residue_band=[.43,1.71]))
    return data


def _read(e,J,R,c):
    prop=[]
    for d in e['settings']:
        weights=[J*d['tag_drive'],R*d['residue_drive'],d['background']]
        total=sum(weights)
        prop.append([w/total if d['read'] in ('any',t) else 0. for w,t in zip(weights,('tag','residue','reference'))])
    objective=e['pattern']
    if objective=='any':
        return np.prod([sum(r) for r in prop],axis=0)
    gaussian=np.exp(-(c*c/R)[:,None]*(1/_R**2-1))
    h2=gaussian@_Q
    h3=gaussian@((1-_R**2)*_Q)*1.5
    total=np.zeros_like(J)
    for labels in product(range(3),repeat=3):
        chance=prop[0][labels[0]]*prop[1][labels[1]]*prop[2][labels[2]]
        if objective=='all_same':
            if labels[0]==labels[1]==labels[2]:
                total+=chance*(h3 if labels[0]==1 else 1.)
            continue
        if objective=='distinct':
            if labels.count(0)>1 or labels.count(2)>1:
                continue
            n=labels.count(1)
            f=1. if n<2 else 1-h2 if n==2 else 1-3*h2+2*h3
        else:
            i,j,k={'only_01':(0,1,2),'only_02':(0,2,1),'only_12':(1,2,0)}[objective]
            if labels[i]!=labels[j]:
                continue
            if labels[i]==1:
                f=h2 if labels[k]!=1 else h2-h3
            else:
                f=int(labels[k]!=labels[i])
        total+=chance*f
    return total


def _expect(e,c,marked):
    j1,j2=(e['tag_band'] or [0.,np.inf]) if marked else [0.,np.inf]
    r1,r2=(e['residue_band'] or [0.,np.inf]) if marked else [0.,np.inf]
    p,q=e['time_band']
    def group(a):
        S=(c/a)**2
        left=max(0.,j1/S,1-r2/S)
        right=min(1.,j2/S,1-r1/S)
        if right<=left:
            return 0.
        lo=a*sqrt(left/(1-left))
        hi=min(9.,a*sqrt(right/(1-right))) if right<1 else 9.
        if hi<=lo:
            return 0.
        cuts=[lo,*[x for x in (.12,.31,.64,1.12,1.87,3.1,5.3,7.3) if lo<x<hi],hi]
        z,w=_grid(cuts)
        resid=S*a*a/(a*a+z*z)
        tag=S*z*z/(a*a+z*z)
        acceptance=-np.expm1(-S*(q-p))*np.exp(-e['quiet']*resid-p*S)
        if marked:
            acceptance*=_read(e,tag,resid,c)
        return exp(-a*a)*(w@(acceptance*np.exp(-z*z)))
    lo=c/sqrt(j2+r2)
    hi=min(9.,c/sqrt(j1+r1)) if j1+r1 else 9.
    cuts=[c/sqrt(x+y) for x in (j1,j2) for y in (r1,r2) if 0<x+y<np.inf]
    return 4/pi*quad(group,lo,hi,points=sorted(set(x for x in cuts if lo<x<hi)),epsabs=4e-11,epsrel=5e-8)[0]


def _answer(e,g):
    if e['observable']=='reference_rate':
        return g*e['drive']
    c=g*e['scale']*sqrt(pi)/2
    v=_expect(e,c,True)
    return v if e['normalization']=='joint' else v/_expect(e,c,False)


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def _literal(e,g,n):
    cut=g*e['scale']/n
    q=e['quiet']
    def finite(t):
        x=cut*sqrt(t+q)
        laplace=exp(-x*x)-sqrt(pi)*x*erfc(x)
        first=cut*sqrt(pi)*erfc(cut*sqrt(t))/(2*sqrt(t))
        return n*first*laplace**(n-1)
    return quad(finite,*e['time_band'],epsabs=5e-12)[0]


def checks():
    g=TRUE_PARAMETER
    e=record([meter()]*3,normalization='joint')
    expected=_answer(e,g)
    c=g*e['scale']*sqrt(pi)
    theory=quad(lambda t:c*exp(-c*sqrt(t+e['quiet']))/(2*sqrt(t)),*e['time_band'],epsabs=5e-12)[0]
    assert abs(theory-expected)<5e-8,(theory,expected)
    literal=[_literal(e,g,n) for n in (120,1200,12000)]
    assert abs(literal[-1]-expected)<2e-5,(literal,expected)
    gate=record([meter('residue')]*3,quiet=1.57)
    pieces=[_answer({**gate,'pattern':p},g) for p in ('all_same','only_01','only_02','only_12','distinct')]
    actual=_answer(gate,g)
    assert abs(sum(pieces)-actual)<4e-9,(pieces,actual)
    return dict(finite_clock_acceptance=literal,clock_intensity_integral=theory,clock_limit=expected,
                residue_partition=pieces,residue_total=actual)
