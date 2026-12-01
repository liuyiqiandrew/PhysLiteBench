from math import log, pi, sqrt

import numpy as np
from scipy.special import gamma, gammainc, gammaincc, roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.103
CALIBRATION_SEED=30654371
NOISE_FRACTION=.0037


def port(a=.69,b=1.22,r=-1):
    return dict(multipliers=[a,b],read=r)


def record(a=None,b=None,**kw):
    base=dict(observable='noise_record',scales=[.76,1.1],coupling=.78,width=1.16,rate=1.,
              total_bands=[None,None],relation='same',normalization='conditional')
    return dict(settings=[a or port(),b or port(1.19,.66)],**{**base,**kw})


def calibration_inputs():
    return [dict(observable='reference_noise',drive=round(.28+1.41*(i+.24)/51,12)) for i in range(51)]


def hidden_inputs():
    same,dist,gate=[],[],[]
    for i in range(14):
        a=port(.37+.086*i,1.48-.077*i,(-1,0,1,-1)[i%4])
        b=port(1.43-.078*i,.39+.082*i,(-1,0,1,-1)[i%4])
        o=dict(scales=[.53+.063*i,1.39-.06*i],coupling=.43+.076*i,width=.57+.07*i,rate=(.47,1.,1.39)[i%3])
        bands=[[.29+.057*i,3.79+.51*i] if i%4==1 else None,[.34+.073*i,6.19-.27*i] if i%3==2 else None]
        same.append(record(a,b,**o,total_bands=bands,normalization=('conditional','conditional','coefficient')[i%3]))
        a=port(1.37-.068*i,.41+.079*i,(0,1,0,-1)[i%4])
        b=port(.42+.077*i,1.47-.076*i,(0,0,1,-1)[i%4])
        dist.append(record(a,b,**o,total_bands=bands[::-1],relation='different',normalization=('conditional','coefficient')[i%2]))
        if i<11:
            a=port(.51+.083*i,1.41-.071*i,-1)
            b=port(1.29-.074*i,.51+.075*i,-1)
            gate.append(record(a,b,**o,relation='any',total_bands=bands,normalization=('coefficient','conditional')[i%2]))
    return dict(same_emitter_fourth_moment_and_joint_gate=same,different_emitter_gaussian_projection=dist,
                three_noise_gate_resolution_regimes=gate)


def _arc(n,a,b):
    x,w=roots_legendre(n)
    return (a+b)/2+(b-a)/2*x,(b-a)/2*w


def _mass(a,band,n):
    left,right=(-13.,51.) if band is None else np.log(band)
    cuts=sorted([left,right]+[v for v in (-10.,-7.,-5.,-3.6,-2.5,-1.6,-.75,.1,1.02,2.03,3.22,4.69,6.53,9.1,13.,19.,28.,39.)
                              if left<v<right])
    x,w=np.hstack([_arc(n,l,h) for l,h in zip(cuts[:-1],cuts[1:],strict=True)])
    s=np.exp(x)
    z=a*sqrt(pi)/(2*np.sqrt(s))
    return s,z,w*a/2*np.exp(-z*z-x/2)


def _palm(t):
    u=np.sqrt(np.sqrt(t*t+49.)-t)
    p=[]
    x,wt=np.hstack([_arc(9,l,h) for l,h in zip((0.,.09,.22,.39,.61,.82),(.09,.22,.39,.61,.82,1.),strict=True)])
    y=u[:,None]*x
    w=u[:,None]*wt
    z=t[:,None]+y*y
    r=y*y*(2*t[:,None]+y*y)/z**2
    d=2*y*np.exp(-y*y*(2*t[:,None]+y*y))*w
    H=[2/sqrt(pi)*np.sum(d*r**(j-1.5),axis=-1) for j in (2,3,4)]
    K=t/4*np.sum(d*r**2,axis=-1)
    return *H,K


def _normal(n,a,b):
    h=(n+1)/2
    choose=lambda x:gammainc(h,x*x/2)
    d=choose(b)-choose(a)
    ok=a*a/2>h
    diff=np.where(ok,gammaincc(h,a*a/2)-gammaincc(h,b*b/2),d)
    return 2**((n-1)/2)*gamma(h)*diff


def _gates(e,A,B):
    W=A+B
    V=(A*B)/W
    sd=np.sqrt(V)
    h=e['width']
    d=e['coupling']
    if e['rate']<1:
        return 2*h/(pi*d*np.sqrt(A*B)),0.,0.
    if e['rate']>1:
        z=2*min(1,h)/np.sqrt(2*pi*W)
        return z,z*V,3*z*V**2
    a,b=abs(1-h)/(d*sd),(1+h)/(d*sd)
    def moment(n):
        k=2*min(1,h)*_normal(n,0.,a)+(1+h)*_normal(n,a,b)-d*sd*_normal(n+1,a,b)
        return k*sd**n/(pi*np.sqrt(W))
    return tuple(moment(n) for n in (0,2,4))


def _score(e,s0,s1,k,l,P):
    S=[s0[:,None],s1[None,:]]
    h0,k3,k4,p0=(q[:,None] for q in k)
    h1,l3,l4,p1=(q[None,:] for q in l)
    W,X,Y=P
    c0=X/S[0]-W
    c1=X/S[1]-W
    b0=Y/S[0]**2-6*X/S[0]+3*W
    b1=Y/S[1]**2-6*X/S[1]+3*W
    h=W+c0*h0+c1*h1+(Y/(S[0]*S[1])+W-X/S[0]-X/S[1])*h0*h1
    diag=(3*W*h0+6*c0*k3+b0*k4,3*W*h1+6*c1*l3+b1*l4)
    off=(W*(1-h0)+2*c0*(h0-k3)+b0*p0,W*(1-h1)+2*c1*(h1-l3)+b1*p1)
    D=[]
    for q in e['settings']:
        R=np.broadcast_arrays(S[0]*q['multipliers'][0],S[1]*q['multipliers'][1])
        norm=R[0]+R[1]
        D.append([v*(q['read'] in (-1,j))/norm for j,v in enumerate(R)])
    F,G=D
    d=np.array(F)*np.array(G)
    same=d[0]*diag[0]+d[1]*diag[1]
    others=d[0]*off[0]+d[1]*off[1]+h*(F[0]*G[1]+F[1]*G[0])
    return dict(any=same+others,same=same,different=others)[e['relation']]


def _answer(e,g,n=10):
    if e['observable']=='reference_noise':
        return g*e['drive']
    a,b=g*np.asarray(e['scales'])
    A,Q,z=_mass(a,e['total_bands'][0],n)
    B,R,w=_mass(b,e['total_bands'][1],n)
    upper=z @ _score(e,A,B,_palm(Q),_palm(R),_gates(e,A[:,None],B[None,:])) @ w
    if e['normalization']=='coefficient':
        return float(upper)
    AA,_,zz=_mass(a,None,n)
    BB,_,ww=_mass(b,None,n)
    return float(upper/(zz @ _gates(e,AA[:,None],BB[None,:])[0] @ ww))


def _finite_gate(e,a,b,eps):
    T=a+b
    V=a*b/T
    C=e['coupling']*eps**e['rate']
    w,ww=_arc(39,-eps,eps)
    r,rr=roots_legendre(87)
    h=e['width']
    lo=np.maximum((-h*eps-w)/C,-12*sqrt(V))
    hi=np.minimum((h*eps-w)/C,12*sqrt(V))
    spread=(hi-lo)[:,None]/2
    y=(hi+lo)[:,None]/2+spread*r
    norm=np.exp(-w*w/(2*T))[:,None]*np.exp(-(y-w[:,None]*b/T)**2/(2*V))/(2*pi*sqrt(T*V))
    measures=ww[:,None]*rr*spread*norm
    return np.array([np.sum(measures*y**k) for k in (0,2,4)])/(eps**((2-e['rate']) if e['rate']<1 else 1.))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    chosen={}
    for rate in (.51,1.,1.49):
        e=record(rate=rate,width=1.23,coupling=.91)
        exact=np.asarray(_gates(e,1.39,.71))
        p=[_finite_gate(e,1.39,.71,x) for x in (1e-3,1e-6,1e-9)]
        assert np.max(abs(p[-1]-exact))<2.4e-4,(p,exact)
        chosen[str(rate)]={'finite':np.asarray(p).tolist(),'limit':exact.tolist()}
    e=hidden_inputs()['different_emitter_gaussian_projection'][5]
    val=[_answer(e,g,n=k) for k in (10,15)]
    assert abs(val[-1]-val[0])<3e-6,val
    return dict(finite_Gaussian_rectangles=chosen,direct_two_point_palm_refinement=val)
