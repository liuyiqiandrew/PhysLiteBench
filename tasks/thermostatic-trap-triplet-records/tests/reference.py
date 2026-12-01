from itertools import product
from math import exp, inf, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx, roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.124
CALIBRATION_SEED=891076530
NOISE_FRACTION=.0037
_K,_W=roots_legendre(134)


def meter(read='any',common=.7,private=1.05,reference=.83):
    return dict(read=read,common=common,private=private,reference=reference)


def record(*slots,**change):
    return dict(observable='trap_record',slots=list(slots),scales=[.73,1.18,.81],
                total=1.54,trim=.29,log_tick=3,boost=1,weak_power=4,
                thermostat=[-.58,.84],thermostat_band=None,weak_mark=-1,
                partition='all_different') | change


def calibration_inputs():
    return [dict(observable='reference_resistance',drive=round(.29+1.36*(i+.41)/52,12))
            for i in range(52)]


def hidden_inputs():
    bank={'thermostat_posterior_at_coexistence':[],'private_pair_identity':[],
          'shared_triplet_and_inclusion_exclusion':[]}
    for i in range(13):
        j=i%4
        X,Y=.39+.081*i,1.58-.08*i
        t0,t1=-.83+.043*i,1.08-.037*i
        base=dict(total=.62+.222*i,scales=[.40+.089*i,1.51-.086*i,.43+.086*i],
                  thermostat=[t0,t1],trim=-1.13+.176*i)
        bank['thermostat_posterior_at_coexistence'].append(
            record(meter('private' if i%2 else 'any',X,Y,1.27),meter('any',Y,X,.53),
                   meter('reference' if i%3 else 'any',X,Y,.42+.068*i),
                   **base,log_tick=[3,3,3,2][j],weak_mark=[0,1,-1,-1][j],
                   partition=['any','all_different','one_pair','any'][j],
                   thermostat_band=[[t0-.05,-.12],[.09,t1+.07],[-.15,.38],[t0-.04,.19]][j]))
        bank['private_pair_identity'].append(
            record(meter('common' if i%2 else 'private',Y,X,.62),
                   meter('private',X,Y,1.42),meter('private',Y,X,.49+.075*i),
                   **base,log_tick=[2,3,4,3][j],weak_power=[4,4,2,4][j],boost=i%2,
                   partition=['one_pair','all_different','one_pair','all_different'][j],
                   thermostat_band=[None,[-.43,.58],[-.79,.27],[.21,t1+.07]][j]))
        bank['shared_triplet_and_inclusion_exclusion'].append(
            record(meter('common' if i%3 else 'any',Y,X,1.65-.09*i),
                   meter('common' if i%2 else 'any',X,Y,.41+.06*i),
                   meter('any' if i%3 else 'reference',Y,X,1.44-.073*i),
                   **base,log_tick=[1,3,4,3][j],boost=(i+1)%2,weak_power=[2,4,2,4][j],
                   partition=['all_same','one_pair','all_different','all_same'][j],
                   thermostat_band=[None,[.08,.6],[-.41,.69],[-.26,.04]][j]))
    return bank


def _moment(s,k):
    def f(v):
        return (v/(s*s+v))**(k-1.5)*exp(-v)/(sqrt(pi)*sqrt(s*s+v))
    return quad(f,0,60,epsabs=1e-11,epsrel=1e-8)[0]


def _closed(s):
    p=sqrt(pi)*s*erfcx(s)
    return 1-p,(1+s*s)-p*(1.5+s*s)


def _pattern(e,mass,common,weak):
    table=[]
    C,A,B=mass
    for j,t in enumerate(e['slots']):
        value=A if j==0 else B
        q=('C','A' if j==0 else 'B','R')
        if value==inf:
            picks=(0.,1.,0.)
        else:
            tpl=(C*t['common'],value*t['private'],t['reference'])
            picks=tuple(x/sum(tpl) for x in tpl)
        table.append([(tag,p) for tag,p,s in zip(q,picks,('common','private','reference'))
                      if p>0. and t['read'] in ('any',s)])
    rule=e['partition']
    answer=0.
    for a,b,c in product(*table):
        tags=[a[0],b[0],c[0]]
        weights=a[1]*b[1]*c[1]
        if rule=='any':
            answer+=weights
            continue
        distinct=len(set(tags))
        if distinct==3:
            probs=(0.,0.,1.)
        elif distinct==2:
            label=next(u for u in tags if tags.count(u)==2)
            repeat={'C':common[0],'B':weak,'R':1.}[label]
            probs=(0.,repeat,1-repeat)
        else:
            H,T=common if tags[0]=='C' else (1.,1.)
            probs=(T,3*(H-T),1-3*H+2*T)
        answer+=weights*probs[('all_same','one_pair','all_different').index(rule)]
    return answer


def _gauss(f,a,b):
    mid=(a+b)/2
    half=(b-a)/2
    return half*sum(w*f(mid+half*x) for x,w in zip(_K,_W))


def _bound(e,marked):
    a,b=e['thermostat']
    if marked and e['thermostat_band'] is not None:
        l,h=e['thermostat_band']
        return max(l,a),min(h,b)
    return a,b


def _limit(e,g):
    a,b=_bound(e,True)
    if a>=b:
        return 0.
    c,s,w=g*sqrt(pi)*np.asarray(e['scales'])/2
    total=e['total']
    pair=(_moment(c/sqrt(total),2),_moment(c/sqrt(total),3))
    q=e['weak_power']
    boost=e['boost']
    a0,b0=_bound(e,False)
    tick=e['log_tick']
    volume=b0-a0
    ordinary=exp(-e['trim'])
    M,selected=0.,0.
    if tick<=3:
        bare=ordinary*quad(lambda u:exp(-u),a0,b0)[0]
        M+=bare
        if e['weak_mark'] in (-1,0):
            c0=s*s if boost else 0.
            if q==2:
                marked=_pattern(e,(total,c0,0.),pair,0.)
            else:
                def conditional(u):
                    return 2*exp(-u*u)/sqrt(pi)*_pattern(e,(total,c0,(w/u)**2),pair,_closed(u)[0])
                marked=_gauss(conditional,0.,8.)
            selected+=ordinary*quad(lambda u:exp(-u),a,b)[0]*marked
    if tick>=3:
        rate=w/(sqrt(pi)*s)
        M+=rate*volume
        if e['weak_mark'] in (-1,1):
            def preparation(z):
                v=s*s/z
                mass=total,inf if boost else v,inf if q==4 else v
                return z*exp(-z)*_pattern(e,mass,pair,1.)
            selected+=rate*(b-a)*_gauss(preparation,0.,42.)
    return selected/M


def predict(inputs,gain):
    return np.array([gain*e['drive'] if e['observable']=='reference_resistance' else _limit(e,gain)
                     for e in inputs])


def _literal(e,g,L,mark):
    a,b=_bound(e,mark)
    if a>=b:
        return 0.
    c,s,w=g*sqrt(pi)*np.asarray(e['scales'])/2
    U=np.exp(-L)
    U2=U*U
    T=e['total']
    q=e['weak_power']
    selected=e['weak_mark'] if mark else -1
    amp=L**e['boost']

    def cloud(C):
        return c*exp(-c*c/C)/(sqrt(pi)*C**1.5) if C>0 else 0.

    def at_offset(h):
        D=s*s/(L+e['log_tick']*log(L)/2+e['trim']+h)
        val=0.
        if selected in (-1,0):
            def intrinsic(t):
                x=(w*U/t)**2
                p=x+D
                C=T-U2*x
                v=2*s/pi*exp(L-s*s/p-t*t)*cloud(C)/p**1.5
                if mark:
                    W=(w/t)**2 if q==4 else x
                    v*=_pattern(e,(C,amp*p,W),_closed(c/sqrt(C)),_closed(t)[0])
                return v
            val+=quad(intrinsic,w*sqrt(U),9.,points=[.009,.12,1.,4.],epsabs=2e-8)[0]
        if selected in (-1,1):
            def exceptional(t):
                p=(s/t)**2
                x=p-D
                C=T-U2*x
                if C<=0 or x<=0:
                    return 0.
                z=w*U/sqrt(x)
                v=2*w/pi*exp(-t*t-z*z)*cloud(C)/x**1.5
                if mark:
                    W=x/U2 if q==4 else x
                    v*=_pattern(e,(C,amp*p,W),_closed(c/sqrt(C)),_closed(z)[0])
                return v
            lo=s/sqrt(D+T/U2)
            hi=s/sqrt(D+U)
            cuts=[x for x in (.023,.28,1.,3.,7.,10.) if lo<x<hi]
            val+=quad(exceptional,lo,hi,points=cuts,epsabs=2e-8,limit=130)[0]
        return val
    return quad(at_offset,a,b,epsabs=3e-8,epsrel=3e-8)[0]


def checks():
    g=TRUE_PARAMETER
    a=record(meter('any'),meter('private'),meter('private'),partition='one_pair',
             thermostat_band=[.09,.78])
    b=record(meter('common'),meter('common'),meter('common'),partition='all_same',
             thermostat_band=[-.51,.32],boost=0,weak_power=2)
    c=record(meter('any'),meter('reference'),meter('reference'),partition='one_pair',
             thermostat_band=[-.46,.78],boost=0,log_tick=1)
    d=record(meter('private'),meter('private'),meter('private'),partition='all_different',
             thermostat_band=[-.46,.78],boost=1,log_tick=5,weak_power=2)
    cases=[a,b,c,d]
    target=predict(cases,g)
    values=[[_literal(e,g,L,True)/_literal(e,g,L,False) for e in cases] for L in (42.,119.,307.)]
    assert np.max(np.abs(target-values[-1]))<.027,(target,values)
    raw=[_closed(x) for x in (.11,.2,.66,1.,2.2,4.7)]
    slow=[[_moment(x,k) for k in (2,3)] for x in (.11,.2,.66,1.,2.2,4.7)]
    assert np.max(np.abs(np.asarray(raw)-slow))<4e-11
    return dict(limit=target.tolist(),literal_temperature_clamps=values,
                conditional_jump_moments=slow)
