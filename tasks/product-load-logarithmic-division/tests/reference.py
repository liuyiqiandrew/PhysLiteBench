from itertools import product
from math import exp, inf, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import erf, erfc, expit

PARAMETER = 'gain'
TRUE_PARAMETER = 1.097
CALIBRATION_SEED = 29081131
NOISE_FRACTION = .0037


def setting(p=(.63,1.22),m=(.72,1.34),read=-1):
    return dict(powers=list(p),multipliers=list(m),read=read)


def shot(a=None,b=None,**kw):
    x = dict(observable='product_record',scales=[.68,1.14],backgrounds=[1.41,1.76],
             gate_powers=[1.12,1.12],log_band=None,overrun_band=None,load_band=None,
             load_bank=-1,relation='any',normalization='conditional')
    return dict(settings=[a or setting(),b or setting((1.39,.58),(1.43,.62))],**{**x,**kw})


def calibration_inputs():
    return [dict(observable='reference_response',drive=round(.257+1.414*(i+.21)/54,12))
            for i in range(54)]


def hidden_inputs():
    equal, unequal, mixed = [],[],[]
    p = (.83,1.12,1.58)
    for i in range(14):
        a=setting((.45+.075*i,1.66-.082*i),(.39+.082*i,1.59-.071*i),(-1,0,1)[i%3])
        b=setting((1.58-.074*i,.43+.089*i),(1.51-.079*i,.45+.087*i),(-1,1,0)[(i//3)%3])
        equal.append(shot(a,b,gate_powers=[p[i%3]]*2,backgrounds=[1.13+.074*i,2.05-.067*i],
                          log_band=([0.,1.],[.12,.47],[.51,.95],None,[.26,.84])[i%5],
                          normalization=('scaled','conditional')[i%2],relation=('any','same_bank','different_element','same_element')[(i//2)%4]))
        heavy=i%2
        q = [p[(i//3+1)%3],p[(i//3+1)%3]]
        q[1-heavy]=p[(i//3)%3] if (i//3)%3!=2 else p[1]
        q[heavy] = max(q)
        q[1-heavy] = min(q[1-heavy],q[heavy])
        if q[0]==q[1]: q[1-heavy]=p[0]
        v = [(.45+.067*i),(.56+.058*i)]; v[heavy]=0.
        w = [(.54+.060*i),(.65+.073*i)]; w[heavy]=0. if i%3 else 1.3
        unequal.append(shot(setting(v,(1.59-.069*i,.39+.089*i)),setting(w,(.47+.077*i,1.57-.071*i),(-1,heavy,1-heavy)[i%3]),
                           gate_powers=q,scales=[.44+.059*i,1.27-.057*i],log_band=(None,[0.,.42],[.53,1.])[i%3],
                           load_bank=-1 if i%3==0 else 1-heavy,load_band=None if i%3==0 else [.23+.067*i,1.41+.52*i],
                           overrun_band=None if i%2 else [1.02+.104*i,3.4+.417*i],
                           relation=('same_element','same_bank','different_element','any')[i%4],normalization=('conditional','scaled')[i%2]))
    for i in range(10):
        a=setting(((.65+.068*i) if i%3 else 0.,(.44+.079*i) if i%2 else 0.),(.48+.098*i,1.61-.083*i),(-1,1,0)[i%3])
        b=setting(((.54+.061*i) if i%2 else 0.,0.),(1.47-.091*i,.62+.061*i))
        mixed.append(shot(a,b,gate_powers=([.83,.83],[1.58,1.12],[.83,1.58])[i%3],
                          relation=('any','different_element','same_element')[i%3],log_band=(None,[.27,1.],[0.,.24])[i%3],
                          normalization=('scaled','conditional')[i%2],overrun_band=[1.03+.133*i,2.76+.771*i]))
    return dict(equal_index_log_alphabet=equal,unequal_index_finite_bank_replay=unequal,
                tail_overshoot_and_bank_amplifiers=mixed)


def _allowed(s,i):
    return s['read'] in (-1,i)


def _equal(e):
    if e['load_band'] is not None:
        return 0.
    value = 0.
    for i,j in product((0,1),repeat=2):
        r = e['relation']
        if (i!=j and r.startswith('same')) or (i==j and r=='different_element'):
            continue
        low,high = e['log_band'] or (0.,1.)
        prob = 1.
        for s,bank in zip(e['settings'],(i,j)):
            if not _allowed(s,bank):
                prob = 0.
                break
            a,b = s['powers']
            if not a+b:
                prob *= s['multipliers'][bank]/sum(s['multipliers'])
            elif bank==0:
                low = max(low,b/(a+b))
            else:
                high = min(high,b/(a+b))
        value += prob*max(0.,high-low)
    return value


def _local(e,g,major,delta,unrestricted):
    minor = 1-major
    r = e['gate_powers'][minor]*delta
    A = pi*g*e['scales'][minor]/4
    b = e['backgrounds'][minor]
    lower,upper = 0.,48.
    if not unrestricted:
        if e['log_band'] is not None and (1-major) not in (e['log_band'][0],e['log_band'][1]):
            return 0.
        if e['load_band'] is not None:
            if e['load_bank']!=minor:
                return 0.
            lower,upper = [A/x for x in e['load_band'][::-1]]

    def integral(u):
        D = exp(-u)
        factor = (A+b*u)**r/sqrt(pi)
        if unrestricted:
            return factor*D
        log_mass = log(b+A/u) if u else inf
        densities = [D,D]
        densities[minor] -= sqrt(pi*u)*erfc(sqrt(u))
        probs = []
        for s in e['settings']:
            p = s['powers']
            a = s['multipliers']
            w = 0. if p[major]>0 else expit(log(a[minor]/a[major])+(p[minor]*log_mass if p[minor] else 0.))
            q = [1,1]
            q[major],q[minor] = 1-w,w
            probs.append([x if _allowed(s,k) else 0. for k,x in enumerate(q)])
        mode = e['relation']
        val = 0.
        for i,j in product((0,1),repeat=2):
            if mode=='same_element':
                weight = densities[i] if i==j else 0.
            elif mode=='same_bank':
                weight = D if i==j else 0.
            elif mode=='different_element':
                weight = D-densities[i] if i==j else D
            else:
                weight = D
            val += probs[0][i]*probs[1][j]*weight
        return factor*val

    if lower==0:
        return quad(integral,lower,upper,weight='alg',wvar=(-.5-r,0.),epsabs=8e-11,limit=120)[0]
    return quad(lambda u:u**(-.5-r)*integral(u),lower,upper,epsabs=8e-11,limit=120)[0]


def _one(e,g):
    if e['observable']=='reference_response':
        return g*e['drive']
    p = e['gate_powers']
    delta = .5/max(p)
    con = e['normalization']=='conditional'
    if p[0]==p[1]:
        val = _equal(e)*(1. if con else delta*g*sqrt(np.prod(e['scales'])))
    else:
        major = int(p[1]>p[0])
        val = _local(e,g,major,delta,False)
        val *= 1/_local(e,g,major,delta,True) if con else sqrt(g*e['scales'][major])
    if e['overrun_band'] is not None:
        a,b = e['overrun_band']
        val *= a**(-delta)-b**(-delta)
    return val


def _direct(e,g,ell):
    A = pi*g*np.asarray(e['scales'])/4
    p0,p1 = e['gate_powers']
    b0,b1 = e['backgrounds']
    lo,hi = e['log_band'] or (0.,1.)

    def tail(x):
        if x>300: return 0.
        t = exp(x/p1)-b1
        return erf(sqrt(A[1]/t)) if t>0 else 1.

    def density(x):
        t = exp(x)
        y = p0*log(t+b0)
        a = max(ell-y,y*(1/hi-1))
        b = y*(1/lo-1) if lo else inf
        f = exp(-x/2-A[0]/t)*sqrt(g*e['scales'][0])/2
        return f*max(0.,tail(a)-tail(b))

    cuts = [-9.,-4.,0.,3.,7.]+[x*ell/p0 for x in (.25,.45,.65,.86,1.,1.2)] + [ell/p0+58]
    cuts = sorted(set(cuts))
    probability = sum(quad(density,l,h,epsabs=3e-28,epsrel=2e-9,limit=140)[0]
                      for l,h in zip(cuts,cuts[1:]))
    return probability*exp(ell*.5/max(p0,p1))/(ell if p0==p1 else 1.)


def predict(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


def checks():
    g = TRUE_PARAMETER
    vals = {}
    for e in [shot(log_band=[.21,.69],normalization='scaled'),shot(gate_powers=[.83,1.58],normalization='scaled')]:
        p = e['gate_powers']
        target = _one(e,g)
        levels = (16.,26.,39.,53.)
        lattice = [_direct(e,g,x) for x in levels]
        estimate = ((levels[-1]*lattice[-1]-levels[-2]*lattice[-2])/(levels[-1]-levels[-2])
                    if p[0]==p[1] else lattice[-1])
        assert abs(estimate-target)<.012*target,(p,target,lattice,estimate)
        vals[str(p)] = dict(target=target,threshold_results=lattice,extrapolated=estimate)
    for p in ([.83,.83],[1.12,1.58],[1.58,.83]):
        e = shot(gate_powers=p)
        assert abs(_one(e,g)-1)<2e-12
        same, different = [_one({**e,'relation':r},g) for r in ('same_element','different_element')]
        assert abs(same+different-1)<2e-10
    return dict(finite_product_threshold_checks=vals)
