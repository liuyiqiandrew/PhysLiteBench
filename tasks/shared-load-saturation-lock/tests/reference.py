from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erf, erfc

PARAMETER = 'gain'
TRUE_PARAMETER = 1.104
CALIBRATION_SEED = 29081118
NOISE_FRACTION = .0037


def shot(**kwargs):
    fields = dict(observable='shared_lock_record',scales=[.68,1.08],backgrounds=[.52,1.13],
                  loadings=[[.81,1.36],[.81,.64]],power=1.26,sign='either',dominant=-1,
                  minor_band=None,relation='any',normalization='conditional')
    return {**fields,**kwargs}


def calibration_inputs():
    return [dict(observable='reference_intensity',drive=round(.251+1.427*(i+.19)/54,12))
            for i in range(54)]


def hidden_inputs():
    cancel, branching, records = [],[],[]
    powers = (.89,1.26,1.73)
    for i in range(14):
        mirror = i%2
        a = .52+.057*i
        x = [a,1.36-.038*i]
        y = [a,.47+.015*i]
        if mirror:
            x,y = x[::-1],y[::-1]
        cancel.append(shot(loadings=[x,y],scales=[.49+.053*i,1.24-.057*i],
                           backgrounds=[.35+.022*i,1.22-.029*i],power=powers[i%3],
                           dominant=(-1,mirror,mirror,1-mirror)[i%4],
                           minor_band=(None,[.36,2.79],[.8,8.36])[i%3],
                           relation=('same','different','any')[i%3],sign=('positive','negative','either')[(i//2)%3],
                           normalization=('scaled','conditional')[i%2]))
    for i in range(12):
        l0 = [.58+.046*i,1.52-.072*i]
        l1 = l0.copy() if i%3==0 else [l0[0]+(.44 if i%2 else -.21),l0[1]-.28]
        branching.append(shot(loadings=[l0,l1],backgrounds=[.41+.019*i,1.32-.027*i],
                              power=powers[i%3],dominant=(-1,0,1)[i%3],
                              sign=('negative','positive','either')[i%3],minor_band=[.36+.18*i,7.21+.78*i],
                              relation=('same','any','different')[i%3],normalization=('conditional','scaled')[i%2]))
    for i in range(10):
        x = [[1.12-.044*i,.47+.056*i],[1.12-.044*i,1.46-.034*i]]
        records.append(shot(loadings=x,backgrounds=[1.36-.04*i,.34+.041*i],
                            scales=[1.28-.07*i,.49+.055*i],power=powers[i%3],sign=('either','positive','negative')[i%3],
                            minor_band=None if i%3==0 else [.27+.17*i,1.63+.21*i],
                            relation=('same','different','any')[(i//2)%3],normalization=('conditional','scaled')[i%2]))
    return dict(one_balanced_loading_and_contrast_zero=cancel,two_or_no_balanced_banks=branching,
                tilted_minority_draws=records)


def _kernel(u,mode):
    if u==0:
        return 0.
    z = (1-u)/u
    f = exp(-z*z)
    diff = sqrt(pi)*z*erfc(z)
    return 2/(sqrt(pi)*u*u)*{'any':f,'same':max(0.,f-diff),'different':diff}[mode]


def _contribution(gain,e,major,restrictions):
    minor = major^1
    p = e['power']
    a,b = np.asarray(e['loadings'])
    eq = np.equal(a,b)
    if eq.any() and not eq[major]:
        return 0.
    if restrictions and e['dominant'] not in (-1,major):
        return 0.
    if eq[major]:
        coeff = p/(a[major]**(p+1))
        c = coeff*(e['backgrounds'][1]-e['backgrounds'][0])
        d = coeff*(b[minor]-a[minor])
        exponent = 1/(2*(p+1))
    else:
        c,d = 1/a[major]**p-1/b[major]**p,0.
        exponent = 1/(2*p)
    A = pi*gain*e['scales'][minor]/4

    def u(t):
        r = sqrt(t/A)
        return r/(1+r)

    condition = e['sign'] if restrictions else 'either'
    tag = e['relation'] if restrictions else 'any'
    band = e['minor_band'] if restrictions else None
    lower,upper = (0.,1.) if band is None else tuple(u(t) for t in band)
    r0 = -c/d if d else -1.
    root = u(r0) if r0>0 else None

    def allowed(sign):
        return condition=='either' or ((sign>0)==(condition=='positive'))

    if root is not None and lower<=root<=upper:
        lam = sqrt(r0/A)

        def smooth(v):
            if v==1:
                return 0.
            coeff = abs(d)*A*(1+lam)*(v+lam*(1-v))/(1-v)**2
            return _kernel(v,tag)*coeff**(-exponent)

        value = 0.
        if lower<root and allowed(-d):
            value += quad(smooth,lower,root,weight='alg',wvar=(0.,-exponent),epsabs=2e-12)[0]
        if root<upper and allowed(d):
            value += quad(smooth,root,upper,weight='alg',wvar=(-exponent,0.),epsabs=2e-12)[0]
    else:
        midpoint = (lower+upper)/2
        if not allowed(c+d*A*(midpoint/(1-midpoint))**2):
            return 0.

        def integrand(v):
            return _kernel(v,tag)*abs(c+d*A*(v/(1-v))**2)**(-exponent)

        value = quad(integrand,lower,upper,epsabs=2e-11,epsrel=3e-10)[0]
    return sqrt(gain*e['scales'][major])*value


def _answer(e,gain):
    if e['observable']=='reference_intensity':
        return gain*e['drive']
    n = sum(_contribution(gain,e,i,True) for i in range(2))
    if e['normalization']=='conditional':
        n /= sum(_contribution(gain,e,i,False) for i in range(2))
    return n


def _direct_finite(e,gain,eps,major):
    minor = 1-major
    w = np.asarray(e['loadings'])
    b = np.asarray(e['backgrounds'])
    A = pi*gain*np.asarray(e['scales'])/4
    p = e['power']
    assert w[0,major]==w[1,major]
    assert e['normalization']=='scaled'
    l,h = e['minor_band']

    def at_minor(x):
        base = b+w[:,minor]*x
        difference = base[1]-base[0]
        if (e['sign']=='positive' and difference<0) or (e['sign']=='negative' and difference>0):
            return 0.
        def distance(y):
            a = min(base)+w[0,major]*y
            return -a**(-p)*np.expm1(-p*np.log1p(abs(difference)/a))
        if distance(x)<=eps:
            threshold = x
        else:
            high = 2*x
            while distance(high)>eps:
                high *= 2
            threshold = brentq(lambda y:distance(y)-eps,x,high,xtol=1e-12)
        z = sqrt(A[minor]/x)
        f = exp(-z*z)
        same = f-sqrt(pi)*z*erfc(z)
        factor = {'any':f,'same':same,'different':f-same}[e['relation']]
        density = sqrt(gain*e['scales'][minor])/(2*x**1.5)*factor
        return density*erf(sqrt(A[major]/threshold))

    k0,k1 = b[1]-b[0],w[1,minor]-w[0,minor]
    r = -k0/k1 if k1 else -1.
    points = [r] if l<r<h else None
    val = quad(at_minor,l,h,epsabs=1e-11,points=points,limit=200)[0]
    return val/eps**(1/(2*(p+1)))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g = TRUE_PARAMETER
    base = shot(loadings=[[.6,.7],[.97,1.13]])
    assert abs(_answer({**base,'relation':'same'},g)-.5)<2e-12
    e = shot(dominant=0,minor_band=[.34,3.76],normalization='scaled',sign='positive',relation='same')
    plain = shot(dominant=0,minor_band=[.34,3.76],normalization='scaled',sign='negative',relation='different')
    failures = {}
    for k in (e,plain):
        target = _answer(k,g)
        finite = [_direct_finite(k,g,x,0) for x in (3e-5,3e-7,3e-9,3e-11)]
        assert abs(finite[-1]-target)<.003*target
        assert abs(finite[-1]-target)<abs(finite[0]-target)/6
        failures[k['sign']] = dict(asymptote=target,finite_locks=finite)
    for i in range(3):
        e = shot(power=(.89,1.26,1.73)[i])
        p,n = [_answer({**e,'sign':sgn},g) for sgn in ('positive','negative')]
        assert abs(p+n-1)<2e-10
        assert _answer({**e,'dominant':1},g)==0.
    return dict(independent_finite_contrast_patches=failures)
