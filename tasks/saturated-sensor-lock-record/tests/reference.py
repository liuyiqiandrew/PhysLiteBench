import numpy as np
from scipy.integrate import quad
from scipy.special import beta,roots_jacobi,roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.091
CALIBRATION_SEED=27239117
NOISE_FRACTION=.0037


def setting(read=-1,shifts=(.48,-.51)):
    return dict(read=read,shifts=list(shifts))


def experiment(a=None,b=None,**kw):
    e=dict(observable='saturation_record',ratio=.56,variances=[.71,1.09],offsets=[-.38,.42],powers=[1.61,1.61],
           response=[.72,1.38],backgrounds=[.21,.49],signal_probe=None,relation='any',normalization='conditional',
           settings=[a or setting(),b or setting(shifts=(-.43,.61))])
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='warm_energy',variance=round(float(v),12),inverse_temperature=round(float(t),12))
            for v in np.linspace(.575,1.235,8) for t in np.linspace(.089,.329,9)]


def hidden_inputs():
    a=[experiment(setting(read=p,shifts=(.54,-.61)),setting(read=q,shifts=(-.63,.55)),powers=[z,z],response=w,
                  signal_probe=s,relation=r,normalization=n)
       for z,w,s in ((1.24,[.57,1.59],None),(1.61,[1.53,.62],dict(center=.81,width=.19)),
                      (2.19,[.84,1.27],dict(center=.22,width=.21)))
       for p,q,r,n in ((-1,-1,'site','conditional'),(-1,-1,'different','conditional'),(0,1,'any','conditional'),
                       (0,0,'site','conditional'),(-1,-1,'any','scaled'))]
    b=[experiment(setting(read=p,shifts=(.65,-.51)),setting(read=q,shifts=(-.59,.68)),powers=z,ratio=v,
                  response=w,signal_probe=s,relation=r,normalization=n)
       for z,w,s,v in (([1.24,2.19],[.57,1.56],dict(center=.71,width=.26),.41),
                         ([2.19,1.24],[1.61,.55],dict(center=.28,width=.19),.68),
                         ([1.61,1.24],[.61,1.49],None,.57))
       for p,q,r,n in ((-1,-1,'site','conditional'),(-1,-1,'different','conditional'),(0,0,'site','conditional'),
                       (1,1,'site','conditional'),(0,1,'any','conditional'),(-1,-1,'bank','scaled'))]
    c=[experiment(setting(read=-1,shifts=(.68,-.59)),setting(read=-1,shifts=(-.69,.66)),
                  powers=z,response=w,backgrounds=b,offsets=o,variances=v,signal_probe=s,
                  relation=r,normalization=n)
       for z,w,b,o,v,s,r,n in (
          ([1.24,1.24],[1.6,1.55],[.72,.01],[-.57,.56],[.58,1.23],dict(center=.5,width=.17),'site','scaled'),
          ([1.24,1.24],[1.6,1.55],[.0,.76],[-.57,.56],[.58,1.23],dict(center=.5,width=.17),'site','scaled'),
          ([2.19,2.19],[.55,1.6],[.62,.73],[.53,-.57],[1.21,.59],dict(center=.12,width=.34),'bank','scaled'),
          ([1.61,2.19],[.58,1.63],[.04,.73],[.53,-.51],[1.18,.63],dict(center=.85,width=.17),'site','conditional'),
          ([1.61,1.61],[.54,1.64],[.68,.18],[-.57,.49],[.91,1.20],dict(center=.89,width=.19),'site','conditional'),
          ([2.19,2.19],[1.64,.54],[.18,.68],[.49,-.57],[1.20,.91],dict(center=.11,width=.19),'different','conditional'))]
    return dict(random_equal_power_ratios=a,unequal_power_population=b,scaled_asymptotic_coefficients=c)


def _measure(e,g):
    c=np.sqrt(2*e['ratio'])/g
    p=np.array(e['powers'])
    omega=np.array(e['response'])
    alpha=.5/p
    K=np.exp(-2*c*np.asarray(e['offsets']))/(16*e['ratio']*np.asarray(e['variances']))
    amplitude=np.sqrt(K/np.pi)/(p*omega**alpha)
    return c,p,alpha,K,amplitude


def _inside(e,c,small,x):
    p=e['powers']
    H=(1. if small==0 else x)/(1+x)
    if p[0]==p[1]:
        weights=[e['response'][i]**(1/p[i])*(1. if i==small else x**(1/p[i])) for i in range(2)]
    else:
        weights=[float(p[i]<p[1-i]) for i in range(2)]
    accepted=[]
    for s in e['settings']:
        raw=np.exp(2*c*np.asarray(s['shifts']))*weights
        allowed=[(w/sum(raw)) if s['read'] in (-1,i) else 0. for i,w in enumerate(raw)]
        accepted.append(allowed)
    a,b=accepted
    r=e['relation']
    if r=='any':
        ans=sum(a)*sum(b)
    elif r=='different':
        ans=a[0]*b[1]+a[1]*b[0]
    else:
        ans=a[0]*b[0]+a[1]*b[1]
    probe=e['signal_probe']
    return ans if probe is None else ans*np.exp(-.5*((H-probe['center'])/probe['width'])**2)


def _one(e,g):
    if e['observable']=='warm_energy':
        return -g*g*e['variance']*e['inverse_temperature']
    c,p,a,_,A=_measure(e,g)
    G=sum(a)
    weight=sum(quad(lambda x:_inside(e,c,j,x),0.,1.,weight='alg',wvar=(a[j]-1,-G),
                    epsabs=2e-11,epsrel=2e-11,limit=190)[0] for j in (0,1))
    if e['normalization']=='scaled':
        return np.prod(A)*weight/G
    return weight/sum(beta(a,1-G))


def predict(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


def _finite_lock(e,g,eps):
    c,p,a,A,L=_measure(e,g)
    G=sum(a)
    t,wt=roots_legendre(38)
    difference=((t+1)/2)**(1/G)
    intensity=0.
    for k in (0,1):
        x,w=roots_jacobi(93,-G,a[k]-1)
        z=(x+1)/2
        w=w*beta(a[k],1-G)/w.sum()
        larger=difference[None,:]/(1-z[:,None])
        small=larger*z[:,None]
        u=[small,larger] if k==0 else [larger,small]
        correction=np.exp(-sum(A[j]*(eps*u[j]/e['response'][j])**(1/p[j]) for j in (0,1)))
        intensity+=w @ correction @ (wt/2)
    return intensity*np.prod(L)/G


def checks():
    g=TRUE_PARAMETER
    e=experiment(powers=[2.19,1.61],backgrounds=[0.,0.],normalization='scaled')
    target=_one(e,g)
    eps=(4e-3,3e-7,2e-16)
    res=[_finite_lock(e,g,x) for x in eps]
    assert all(x<y for x,y in zip(res,res[1:])) and abs(res[-1]-target)<6e-7
    p=setting(read=1)
    e=experiment(p,p,powers=[1.24,2.19],relation='site')
    assert _one(e,g)==0.
    x=experiment(powers=[1.61,1.61],relation='site',signal_probe=dict(center=.72,width=.31))
    y=dict(x,signal_probe=dict(center=.28,width=.31),response=x['response'][::-1],
          settings=[dict(z,shifts=z['shifts'][::-1]) for z in x['settings']])
    assert abs(_one(x,g)-_one(y,g))<2e-13
    return dict(finite_epsilon_values=eps,finite_scaled_lock_probabilities=res,limit_scaled_lock_probability=target,
                mirror_error=abs(_one(x,g)-_one(y,g)))
