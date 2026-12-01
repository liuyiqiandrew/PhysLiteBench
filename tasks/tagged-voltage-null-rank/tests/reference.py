from math import cosh, exp, inf, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import erf, roots_legendre

PARAMETER = 'gain'
TRUE_PARAMETER = 1.106
CALIBRATION_SEED = 29081181
NOISE_FRACTION = .0037


def probe(v=(.71,-.64),c=.43,w=.37):
    return dict(vector=list(v),center=c,width=w)


def shot(**kw):
    e = dict(observable='voltage_record',scale=.87,tag_codes=[7,14],residual_codes=[12,6],
             correlations=[.57,1.],fraction_band=None,residual_band=None,probe=None,
             normalization='conditional')
    return {**e,**kw}


def calibration_inputs():
    return [dict(observable='reference_variance',drive=round(.255+1.428*(i+.23)/54,12))
            for i in range(54)]


def hidden_inputs():
    degenerate,soft,ordinary = [],[],[]
    for i in range(12):
        tags,rest = (([6,12],[7,14]),([12,6],[16,8]),([9,9],[14,14]),([14,7],[12,6]))[i%4]
        sign = -1. if i%3==0 else 1.
        degenerate.append(shot(scale=.46+.067*i,tag_codes=tags,residual_codes=rest,correlations=[sign,sign],
                                fraction_band=(None,[0.,.41],[.29,.9],[.62,1.])[i%4],
                                residual_band=None if i%3 else [.21+.085*i,1.69+.62*i],
                                probe=probe((.86-.063*i,.51+.032*i),-.87+.147*i,.23+.036*(i%10)),
                                normalization=('scaled','conditional')[i%2]))
    for i in range(14):
        soft.append(shot(scale=1.21-.058*i,tag_codes=[4+i%6,16-i%7],residual_codes=[14-i%7,5+i%8],
                         correlations=([.57,1.],[-1.,1.],[1.,-1.],[0.,-1.],[-.54,1.])[i%5],
                         fraction_band=(None,[0.,.43],[.18,.72],[0.,.67])[i%4],
                         residual_band=([.23,.99],[.82,2.31],None,[1.19,6.42])[i%4],
                         probe=probe((.91-.118*i,-.89+.111*i),.83-.133*i,.24+.031*(i%9)),
                         normalization=('conditional','scaled')[(i//2)%2]))
    for i in range(12):
        ordinary.append(shot(scale=.51+.054*i,tag_codes=[17-i%9,5+i%9],residual_codes=[6+i%8,14-i%8],
                              correlations=([-1.,.57],[.57,-.54],[1.,0.],[-.54,.57])[i%4],
                              fraction_band=(None,[.36,1.],[.22,.69],[0.,.53])[i%4],
                              residual_band=([.31,1.2],None,[2.54,16.4],[.58,3.76])[i%4],
                              probe=probe((.67-.112*i,.85-.074*i),-.91+.149*i,.23+.041*i),
                              normalization=('scaled','conditional')[(i//2)%2]))
    return dict(exact_parallel_signal_directions=degenerate,logarithmic_small_tag_selection=soft,
                regular_gaussian_projection_and_bands=ordinary)


def _square_root(c):
    return np.array([[sqrt((1+c)/2),sqrt((1-c)/2)],
                     [sqrt((1+c)/2),-sqrt((1-c)/2)]])


def _sectors(e):
    a,b = np.asarray(e['tag_codes'])/10,np.asarray(e['residual_codes'])/10
    l,r = e['correlations']
    base = _square_root(l)
    return base,a[:,None]*base,b[:,None]*_square_root(r)


def _reading(probe,v):
    if probe is None:
        return 1.
    var = v@v+probe['width']**2
    return probe['width']/sqrt(var)*exp(-.5*probe['center']**2/var)


def _invradial(A,index,band):
    low,high = (0.,inf) if band is None else (A/band[1],A/band[0])
    return quad(lambda z:exp(-z)*(z/A)**index,low,high,epsabs=3e-12,epsrel=3e-10)[0]


def _coefficient(e,g,read):
    L,G,H=_sectors(e)
    A=pi*g*e['scale']/4
    tag,res=e['correlations']
    a,b=e['tag_codes'],e['residual_codes']
    rank=int(not (tag==res and abs(tag)==1 and a[0]*b[1]==a[1]*b[0]))+1
    fb = e['fraction_band'] if read else None
    rb = e['residual_band'] if read else None
    p = e['probe'] if read else None
    angle = np.asarray(p['vector'])@L if p is not None else np.zeros(2)
    l,h=fb or (0.,1.)
    if rank==2 and abs(res)==1:
        if l>0: return 0.
        q=b[1]*res/10,-b[0]/10
        mode = np.asarray(q)@G
        size = np.linalg.norm(mode)
        v=angle-(angle@mode)*mode/(size*size)
        return _invradial(A,1.,rb)*_reading(p,v)/(pi*pi*size)
    l=log(l/(1-l)) if l else -58.
    h=log(h/(1-h)) if h<1 else 58.

    def rate(y):
        ratio=exp(.5*y)
        full=np.column_stack([ratio*G,H])
        frame,s,R=np.linalg.svd(full,full_matrices=False)
        v=np.r_[angle,0.,0.]
        C=R[:rank]
        zz=v-(C@v)@C
        if rank==1:
            density=1/(sqrt(2*pi)*s[0]*max(abs(frame[:,0])))
        else:
            density=1/(2*pi*np.prod(s))
        return density*_reading(p,zz)/(2*pi*cosh(y/2))

    locations=sorted({l,h,*(x for x in (-17.,-7.,-2.,0.,2.,7.,17.) if l<x<h)})
    total=sum(quad(rate,a,b,epsabs=3e-12,epsrel=2e-9,limit=110)[0] for a,b in zip(locations,locations[1:]))
    return _invradial(A,rank/2,rb)*total


def _answer(e,g):
    if e['observable']=='reference_variance':
        return g*e['drive']
    n=_coefficient(e,g,True)
    return n/_coefficient(e,g,False) if e['normalization']=='conditional' else n


def _literal(e,T,eps):
    _,G,H=_sectors(e)
    C,D=G@G.T,H@H.T
    n=np.array([e['correlations'][1]*e['residual_codes'][1],-e['residual_codes'][0]])/10
    coefficient=n@C@n
    x,w=roots_legendre(22)
    z=eps*x
    k=np.linalg.det(C)

    def score(v):
        u=exp(v)
        variance0=T*(C[0,0]*u+D[0,0])
        m=(C[0,1]*u+D[0,1])*T*z/variance0
        sd=sqrt(T*T*u*(coefficient+u*k)/variance0)
        accept=.5*(erf((eps-m)/(sqrt(2)*sd))-erf((-eps-m)/(sqrt(2)*sd)))
        f=np.exp(-z*z/(2*variance0))/(sqrt(2*pi*variance0))
        return (w@(accept*f))/(8*pi*eps*cosh(v/2))

    cross=2*log(eps)
    cuts=sorted({-93.,-41.,-16.,-7.,0.,8.,31.,49.,cross-7.,cross,cross+7.})
    return sum(quad(score,a,b,epsabs=4e-10,epsrel=3e-9)[0] for a,b in zip(cuts,cuts[1:])),1/(pi*pi*T*sqrt(coefficient))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=shot(tag_codes=[8,16],residual_codes=[7,14],correlations=[-1.,-1.],probe=probe((.81,.81),.51,.32))
    ref=_answer(e,g)
    known=exp(-.5*(.51/.32)**2)
    assert abs(known-ref)<2e-13
    e=shot(correlations=[.57,1.])
    limits=[1e-5,1e-8,1e-11,1e-13]
    counts=[_literal(e,1.31,x)[0] for x in limits]
    target=_literal(e,1.31,1e-6)[1]
    slope=(counts[-1]-counts[-2])/log(limits[-2]/limits[-1])
    assert abs(target-slope)<.001*target,(target,slope,counts)
    return dict(finite_square_window_coefficient=target,finite_extrapolated_coefficient=slope,
                raw_square_window_before_log=counts,parallel_noiseless_probe=ref)
