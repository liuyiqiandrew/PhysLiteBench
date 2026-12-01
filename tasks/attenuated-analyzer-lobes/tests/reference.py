from fractions import Fraction
from itertools import product
from math import cos, exp, inf, log, pi, sin

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.155
CALIBRATION_SEED=75107702
NOISE_FRACTION=.0037
_X,_W=roots_legendre(19)


def experiment(**changes):
    return dict(observable='lobe_record',mean_y=.39,thermal_scale=.84,field=.91,axis=.79,lobes=[1,2],
                offset=.57,offset_tick=12,shutter_ticks=[0,24],widths=[.89,1.02],side=0,pole=0,bands=[None,None,None]) | changes


def calibration_inputs():
    return [dict(observable='reference_alignment',drive=round(.27+1.41*(i+.47)/52,12)) for i in range(52)]


def _powers(lobes,bias,t):
    h=Fraction(t,12) if bias!=0. and t<12 else Fraction(1)
    return [2-h*(1-Fraction(1,1+2*j)) for j in lobes]


def _match(lobes,bias,t):
    grading=_powers(lobes,bias,t)
    return [int((max(grading)-x)*180) for x in grading]


def hidden_inputs():
    groups={'paired_high_order_lobes':[],'logarithm_at_equal_shutter_power':[],'selective_attenuation':[]}
    for i in range(13):
        common=dict(mean_y=-.87+.157*i,thermal_scale=.48+.073*i,field=1.43-.081*i,axis=-2.61+.423*i,
                    widths=[.52+.059*i,1.26-.062*i])
        L=[1,2] if i%2 else [2,1]
        b=[.49,-.72,0.,.34][i%4]
        t=[12,7,9,16][i%4]
        signs=(-1)**i
        radii=[None,[0.,.55],[-.65,0.],[-.49,.62],[.18,1.19]][i%5]
        volt=[None,[-.79,.46],[.09,.73],[-.92,.31]][i%4]
        groups['paired_high_order_lobes'].append(experiment(**common,lobes=L,offset=b,offset_tick=t,
                  shutter_ticks=_match(L,b,t),pole=signs,side=0 if i%3 else -signs,bands=[None,volt,radii]))
        L=[0,2] if i%2 else [2,0]
        groups['logarithm_at_equal_shutter_power'].append(experiment(**common,lobes=L,offset=b,offset_tick=t,
                  shutter_ticks=_match(L,b,t),pole=1 if L[0]==0 else -1,side=0,bands=[volt,None,None if i%3 else radii]))
        L=[i%3,(i+1)%3]
        M=_match(L,b,t)
        M[i%2]+=1+i%3
        groups['selective_attenuation'].append(experiment(**common,lobes=L,offset=b,offset_tick=t,
                  shutter_ticks=M,pole=0 if i%2 else signs,side=signs,bands=[volt,None,radii]))
    return groups


def _limits(e,mark):
    widths=[*e['widths'],inf]
    B=e['bands'] if mark else [None,None,None]
    return [(max(-w,b[0]),min(w,b[1])) if b is not None else (-w,w) for w,b in zip(widths,B)]


def _weighted_thermal(mu,sig,B,alpha,sign):
    lo,hi=sorted(y*sign for y in B)
    lo=max(0.,lo)
    if hi<=lo:
        return 0.
    density=lambda y:exp(-.5*((sign*y-mu)/sig)**2)
    if alpha==1.:
        return density(0.) if lo==0. else 0.
    p=lambda y:density(y)*y**(-alpha)
    if lo>0.:
        return quad(p,lo,hi,epsabs=2e-11)[0]
    cut=min(1.,hi)
    value=quad(density,0.,cut,weight='alg',wvar=(-alpha,0.),epsabs=2e-11)[0]
    return value+(quad(p,cut,hi,epsabs=2e-11)[0] if cut<hi else 0.)


def _area(U,V,theta,B,alpha,d):
    def h(x):
        a,b=sorted(d*(v-B-theta*x) for v in V)
        return (max(0.,b)**alpha-max(0.,a)**alpha)/alpha
    cut=sorted((z-B)/theta for z in V if U[0]<(z-B)/theta<U[1])
    return quad(h,*U,points=cut,epsabs=2e-11)[0]


def _scales(e):
    return [(v+Fraction(tick,180),exponent>0) for v,tick,exponent in
           zip(_powers(e['lobes'],e['offset'],e['offset_tick']),e['shutter_ticks'],e['lobes'])]


def _lim(e,g,mark):
    U,V,Y=_limits(e,mark)
    if any(a>=b for a,b in (U,V,Y)):
        return 0.
    scales=_scales(e)
    lead=min(scales)
    biases=e['offset_tick'],e['offset']
    offset=biases[1] if biases[0]==12 else 0.
    big=biases[0]<12 and biases[1]!=0.
    SIG=g*e['thermal_scale']
    total=0.
    for i,side,sign in product(range(2),(-1,1),(-1,1)):
        m=1-2*i
        if scales[i]!=lead or mark and (e['pole'] not in (0,m) or e['side'] not in (0,side)):
            continue
        k=1+2*e['lobes'][i]
        coef=2.**(e['lobes'][1-i]-e['lobes'][i])
        order=1/k
        theta=0. if m==1 else pi
        rho=exp(g*e['field']*cos(theta-e['axis']))
        n=_weighted_thermal(e['mean_y'],SIG,Y,order,sign)
        if big:
            vol=(U[1]-U[0])*(V[1]-V[0]) if biases[1]*side*sign<0. else 0.
            extra=biases[0]/12 if k==1 else abs(biases[1])**(order-1)
            vol*=extra
        else:
            vol=_area(U,V,m,offset,order,sign*side)
        total+=rho*n*vol/coef**order/k
    return total


def predict(inputs,gain):
    return np.array([np.tanh(e['drive']*gain) if e['observable']=='reference_alignment' else
                     _lim(e,gain,True)/_lim(e,gain,False) for e in inputs])


def _gauss(f,a,b):
    if b<=a:
        return 0.
    return (b-a)/2*(_W@f((a+b)/2+(b-a)/2*_X))


def _literal(e,g,L,marked):
    U,V,Y=_limits(e,marked)
    if any(a>=b for a,b in (U,V,Y)):
        return 0.
    h=e['offset_tick']/12
    bias=e['offset']*exp((1-h)*L)
    sigma=g*e['thermal_scale']
    mu=e['mean_y']
    leading=float(min(_scales(e))[0])
    mass=0.
    for i,side in product((0,1),(-1,1)):
        pole=1-2*i
        if marked and (e['pole'] not in (0,pole) or e['side'] not in (0,side)):
            continue
        grade=leading-1-e['shutter_ticks'][i]/180
        a,b=e['lobes'][i],e['lobes'][1-i]
        p=1+2*a

        def sample(t):
            phi=exp(t)
            xi=pole*cos(phi)
            f=side*sin(phi)*(2*sin(phi/2)**2)**a*(2*cos(phi/2)**2)**b*exp(L)
            theta=(0. if i==0 else pi)+pole*side*phi
            angle=exp(g*e['field']*cos(theta-e['axis']))

            def sample_u(u):
                v0=bias+xi*u
                if abs(f)<.13:
                    z,q=sorted((v-v0)/f for v in V)
                    z,q=max(z,Y[0]),min(q,Y[1])
                    return max(0.,ndtr((q-mu)/sigma)-ndtr((z-mu)/sigma)) if q>z else 0.
                lo,hi=sorted(f*y+v0 for y in Y)
                clear=lambda v:np.exp(-.5*(((v-v0)/f-mu)/sigma)**2)/(np.sqrt(2*pi)*sigma*abs(f))
                return _gauss(clear,max(lo,V[0]),min(hi,V[1]))

            nodes={*U}
            if abs(xi)>1e-13:
                nodes.update((v-bias-f*y)/xi for v,y in product(V,[*Y,mu-sigma*7,mu,mu+sigma*7])
                             if U[0]<(v-bias-f*y)/xi<U[1])
            nodes=sorted(nodes)
            f_u=lambda a:np.array([sample_u(x) for x in a])*np.exp(-.5*(a*exp(-L))**2)
            return angle*exp(t+grade*L)*sum(_gauss(f_u,l,r) for l,r in zip(nodes,nodes[1:]))

        lo,hi=-(L+42)/p-8,log(pi/2)
        points=sorted({v for v in [-L/p,-h*L/p,-3.,-1.,0.] if lo<v<hi})
        mass+=quad(sample,lo,hi,points=points,epsabs=8e-7,epsrel=7e-6,limit=240)[0]
    return mass


def checks():
    g=TRUE_PARAMETER
    a=experiment(pole=1,bands=[None,[-.53,.69],[-.41,.85]])
    b=experiment(lobes=[1,2],offset=-.71,offset_tick=7,shutter_ticks=[0,14],pole=-1,
                 bands=[[-.47,.38],None,[0.,.79]])
    c=experiment(lobes=[0,2],shutter_ticks=[0,144],pole=-1)
    assert _match(b['lobes'],b['offset'],b['offset_tick'])==b['shutter_ticks']
    values=predict([a,b,c],g)
    actual=[[_literal(e,g,L,True)/_literal(e,g,L,False) for e in [a,b,c]] for L in (27.,92.)]
    assert np.max(np.abs(values[:2]-actual[-1][:2]))<.012,(values,actual)
    assert 0. < actual[-1][2] < actual[0][2] and values[2]==0.,(values,actual)
    return dict(limiting_records=values.tolist(),literal_finite_angles=actual)
