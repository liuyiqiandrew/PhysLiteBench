from functools import lru_cache
from math import asin, exp, factorial, inf, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import qmc

PARAMETER = 'gain'
TRUE_PARAMETER = 1.104
CALIBRATION_SEED = 29081187
NOISE_FRACTION = .0037


def pulse(f=(.73,-.51),r=.56,b=-.48,d=.41,on=True,read='any',band=None):
    return dict(fields=list(f),root_bonus=r,leaf_bonus=b,detune=d,leaf_on=on,read=read,outside_band=band)


def shot(a=None,b=None,**kw):
    fields = dict(observable='family_record',ratio=.54,variances=[.71,1.11],root_window=[-.91,.48],
                  leaf_window=[-.57,1.15],leaf_count=2,relation='same_family',normalization='conditional')
    return dict(settings=[a or pulse(),b or pulse((-.62,.76),-.43,.61,-.38)],**{**fields,**kw})


def calibration_inputs():
    return [dict(observable='warm_energy',variance=round(.512+.693*(i+.21)/54,12),inverse_temperature=round(.09+.24*((i*19)%54+.22)/54,12))
            for i in range(54)]


def hidden_inputs():
    bulk,marked,gates=[],[],[]
    for i in range(14):
        a=pulse((.83-.109*i,-.84+.123*i),.72-.103*i,-.68+.101*i,.87-.108*i,
                i%3!=0,('outside','any','root','root_bulk')[i%4],[.22,.89] if i%4==0 else None)
        b=pulse((-.78+.117*i,.82-.124*i),-.74+.11*i,.79-.107*i,-.81+.115*i,
                i%4!=0,('root','outside','any','leaf')[(i//2)%4],None)
        bulk.append(shot(a,b,ratio=.39+.025*i,variances=[.52+.053*i,1.21-.049*i],leaf_count=i%4,
                         root_window=[-1.44+.047*i,.26+.09*i],leaf_window=[-1.12+.054*i,1.45-.051*i],
                         relation=('any','different_family','same_family')[(i//3)%3],normalization=('conditional','joint')[i%2]))
    for i in range(12):
        a=pulse((.48-.086*i,.69-.119*i),.54-.09*i,-.62+.131*i,.73-.123*i,
                i%5!=4,('leaf','any','root')[i%3])
        b=pulse((-.62+.117*i,-.8+.102*i),-.53+.094*i,.75-.127*i,-.7+.052*i,
                i%4!=3,('any','root','leaf','root_bulk')[(i//2)%4])
        marked.append(shot(a,b,leaf_count=1+i%3,relation=('same_site','same_family','same_site','any')[i%4],
                           leaf_window=[-1.39+.091*i,.14+.128*i],root_window=[-.91+.079*i,.41+.079*i],
                           normalization=('joint','conditional')[(i//2)%2]))
        a=pulse((-.72+.113*i,.72-.134*i),-.83+.146*i,.4,.32-.091*i,True,'outside',[.09+.047*i,.61+.113*i])
        b=pulse((.68-.096*i,-.74+.134*i),.83-.132*i,-.56,.71-.136*i,i%2==0,'any')
        gates.append(shot(a,b,variances=[1.2-.047*i,.55+.053*i],leaf_count=i%4,normalization='conditional',
                          relation=('different_family','any')[i%2]))
    return dict(critical_outer_cone_and_marked_root=bulk,actual_boosted_leaf_identity=marked,
                outside_address_bands_with_root_memory=gates)


def _sector(sig,h,band):
    v=sig*sig
    mean=h*v
    gain=exp(.5*np.sum(h*h*v))
    width=sqrt(v.sum())
    at=-mean.sum()/width
    m=v[0]/sum(v)
    sd=sqrt(v[0]*v[1]/sum(v))
    lo,hi=band or (0.,inf)
    def integrand(k):
        mid=mean[0]+m*width*k
        return (ndtr((hi-mid)/sd)-ndtr((lo-mid)/sd))*exp(-k*k/2)/sqrt(2*pi)
    return gain*quad(integrand,at,inf,epsabs=1e-12,epsrel=1e-10)[0]


@lru_cache(maxsize=8)
def _sample(dim,power,seed):
    return qmc.Sobol(dim,scramble=True,seed=seed).random_base2(power)


def _outcome(e,g,order=16,seed=887491):
    if e['observable']=='warm_energy':
        return -g*g*e['variance']*e['inverse_temperature']
    c=sqrt(2*e['ratio'])/g
    sig=g*np.sqrt(e['variances'])
    n=e['leaf_count']
    uniform=_sample(n+1,order,seed)
    u,v=[np.exp(c*np.asarray(e[k])) for k in ('root_window','leaf_window')]
    parent=np.log(u[0]+np.diff(u)[0]*uniform[:,0])/c
    jumps=np.log(v[0]+np.diff(v)[0]*uniform[:,1:])/c
    output=[]
    for s in e['settings']:
        h=c*np.asarray(s['fields'])-s['detune']
        total=_sector(sig,h,None)
        root=np.exp(c*(s['root_bonus']-parent))
        tilt=sig[1]*h[1]
        X=exp(tilt*tilt/2)*ndtr(tilt)*root
        masses=np.exp(c*(s['leaf_bonus']-jumps))*root[:,None] if s['leaf_on'] else np.zeros_like(jumps)
        M=masses.sum(axis=1)
        den=total+X+M
        read=s['read']
        root_bulk=X if read in ('any','root','root_bulk') else 0.
        within=masses if read in ('any','root','leaf') else np.zeros_like(masses)
        exterior=_sector(sig,h,s['outside_band']) if read in ('any','outside') else 0.
        R=(root_bulk+within.sum(axis=1))/den
        output.append((R+exterior/den,R,within/den[:,None]))
    p,q=output
    exact=np.sum(p[2]*q[2],axis=1)
    family=p[1]*q[1]
    full=p[0]*q[0]
    ans = np.mean({'same_site':exact,'same_family':family,'different_family':full-family,'any':full}[e['relation']])
    if e['normalization']=='joint':
        x,y=np.array([u[1]-u[0],v[1]-v[0]])/(c*sqrt(2*pi)*sig)
        ans*=x*np.exp(-x-y)*y**n/factorial(n)
    return float(ans)


def _finite(N,g,ratio,w,var,count):
    sig=g*sqrt(var)
    c=sqrt(2*ratio)/g
    shift=log(N)/(2*c)
    local=quad(lambda u:exp(c*u-(shift+u)**2/(2*N*sig**2))/(sqrt(2*pi)*sig),*w)[0]
    inv=exp(-ratio*var*N)
    survival=(1-count*inv)*np.log1p(-local*inv)/inv if inv else -local
    falling=np.prod([1-j*inv for j in range(count)])
    return falling*exp(survival)*local**count/factorial(count)


def predict(inputs,gain):
    return np.array([_outcome(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    a,b=g*np.sqrt([.61,1.13])
    exact=.25+asin(a/sqrt(a*a+b*b))/(2*pi)
    assert abs(_sector(np.array([a,b]),np.zeros(2),None)-exact)<2e-12
    e=shot(leaf_count=0,relation='any')
    assert abs(_outcome(e,g)-1)<2e-14
    g0=e['variances'][0]; c=sqrt(2*e['ratio'])/g
    l,h=np.exp(c*np.asarray(e['root_window']))
    m=(h-l)/(c*sqrt(2*pi*g*g*g0))
    target=m*exp(-m)
    finite=[_finite(n,g,e['ratio'],e['root_window'],g0,1) for n in (120,480,1920,7680)]
    assert abs(finite[-1]-target)<.00034
    assert abs(finite[-1]-target)<abs(finite[0]-target)/9
    error=max(abs(_outcome(x,g)-_outcome(x,g,17,990487)) for x in sum(hidden_inputs().values(),[])[::5])
    assert error<5e-5
    return dict(outside_cone_solid_angle=exact,finite_root_count=finite,limiting_root_count=target,
                qmc_refinement=error)
