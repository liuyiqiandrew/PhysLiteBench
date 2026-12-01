import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx,k0

PARAMETER='gain'
TRUE_PARAMETER=1.089
CALIBRATION_SEED=27081181
NOISE_FRACTION=.0037


def setting(read=-1,shifts=(.48,-.58)):
    return dict(read=read,shifts=list(shifts))


def experiment(a=None,b=None,**kw):
    e=dict(observable='lock_record',ratio=.57,variances=[.73,1.08],offsets=[-.37,.43],target_ratio=1.27,
           backgrounds=[.17,.62],lock='linear',total_band=None,relation='any',normalization='conditional',
           settings=[a or setting(),b or setting(shifts=(-.51,.49))])
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='warm_energy',variance=round(float(v),12),inverse_temperature=round(float(t),12))
            for v in np.linspace(.554,1.246,8) for t in np.linspace(.091,.329,8)]


def hidden_inputs():
    a=[experiment(setting(read=p,shifts=(.64,-.58)),setting(read=q,shifts=(-.67,.61)),lock=k,
                  backgrounds=b,target_ratio=x,total_band=w,normalization=n,relation=r)
       for b,x,w,p,q,n,r in (([0.,0.],1.,None,-1,-1,'scaled','any'),([0.,0.],1.47,[.39,2.81],-1,-1,'conditional','site'),
                             ([.81,.29],.69,None,0,0,'conditional','site'),([.15,.72],.54,None,-1,-1,'conditional','different'),
                             ([.74,.56],1.61,[3.11,12.4],1,1,'conditional','site'),([.29,.78],1.15,[.34,.67],1,-1,'scaled','bank'),
                             ([.15,.37],1.38,[5.62,23.1],-1,-1,'conditional','any'))
       for k in ('linear','ratio')]
    b=[experiment(setting(read=p,shifts=(.62,-.63)),setting(read=q,shifts=(-.51,.61)),lock='reciprocal',
                  backgrounds=b,target_ratio=x,total_band=w,normalization=n,relation=r)
       for b,x,w,p,q,n,r in (([.86,.17],.52,None,-1,-1,'conditional','any'),
                            ([.86,.17],.52,None,-1,-1,'conditional','site'),
                            ([.86,.17],.52,None,-1,-1,'conditional','bank'),
                            ([.86,.17],.52,None,-1,-1,'conditional','different'),
                            ([.27,.82],1.52,None,1,1,'conditional','site'),([.27,.82],1.52,None,1,1,'scaled','site'),
                            ([.12,.32],1.52,None,0,1,'conditional','site'),([.12,.32],1.52,None,0,1,'conditional','different'),
                            ([.67,.68],1.06,[.58,22.9],-1,-1,'conditional','any'),([.67,.68],1.06,None,-1,-1,'scaled','any'),
                            ([.67,.68],1.06,[.58,22.9],-1,-1,'scaled','bank'),([0.,0.],1.,None,-1,-1,'scaled','any'))]
    c=[experiment(setting(read=p,shifts=(.61,-.71)),setting(read=q,shifts=(-.61,.42)),lock=k,ratio=v,
                  variances=y,offsets=o,backgrounds=b,target_ratio=x,total_band=w,normalization=n,relation=r)
       for k,v,y,o,b,x,w,p,q,n,r in (
          ('ratio',.71,[1.18,.56],[.62,-.49],[.74,.31],.64,[1.21,4.24],1,1,'conditional','site'),
          ('ratio',.71,[1.18,.56],[.62,-.49],[.74,.31],.64,[1.21,4.24],1,1,'conditional','different'),
          ('linear',.39,[.56,1.24],[-.63,.62],[.24,.78],1.61,[.35,1.11],0,0,'conditional','site'),
          ('ratio',.39,[.56,1.24],[-.63,.62],[.24,.78],1.61,[.35,1.11],0,0,'conditional','site'),
          ('linear',.69,[1.18,.59],[.48,-.54],[.07,.86],.44,[.32,.74],1,1,'conditional','bank'),
          ('ratio',.69,[1.18,.59],[.48,-.54],[.07,.86],.44,[.32,.74],1,1,'conditional','bank'),
          ('reciprocal',.39,[.57,1.25],[-.62,.63],[.12,.85],.48,None,-1,-1,'scaled','site'),
          ('reciprocal',.72,[1.22,.58],[.59,-.61],[.77,.14],1.66,None,-1,-1,'scaled','site'),
          ('linear',.44,[.62,1.11],[-.53,.57],[.11,.76],.52,None,1,-1,'conditional','site'),
          ('ratio',.56,[.81,1.17],[.44,-.43],[.82,.05],1.39,None,-1,0,'conditional','site'))]
    return dict(linear_and_ratio_measures=a,reciprocal_tail_and_closed_mass_band=b,selected_same_site_returns=c)


def _score(e,c,x,y,second):
    calc=[]
    for p in e['settings']:
        q=y*np.exp(2*c*(p['shifts'][1]-p['shifts'][0]))
        den=x+q
        calc.append((x/den if p['read'] in (0,-1) else 0.,q/den if p['read'] in (1,-1) else 0.))
    a,b=calc
    common=a[0]*b[0]*second[0]+a[1]*b[1]*second[1]
    all_=sum(a)*sum(b)
    return {'any':all_,'bank':a[0]*b[0]+a[1]*b[1],'site':common,'different':all_-common}[e['relation']]


def _one(e,g):
    if e['observable']=='warm_energy':
        return -g*g*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/g
    shape=np.exp(-2*c*np.asarray(e['offsets']))/(16*e['ratio']*np.asarray(e['variances']))
    p,q=e['backgrounds']
    h=e['target_ratio']
    delta=h*p-q
    mode=e['lock']
    cond=e['normalization']=='conditional'
    if mode=='reciprocal':
        edge=np.sqrt(h*np.prod(shape))/np.pi
        return 0. if e['total_band'] is not None else _score(e,c,1.,h,[1.,1.])*(1. if cond else edge)
    anchor=0 if delta>=0 else 1
    constant,slope=(delta,1+h) if anchor==0 else (-delta/h,1.+1/h)
    stretch=1. if anchor==0 else 1/h
    def density(v,mark):
        if v<=0.:
            return 0.
        x0=shape[anchor]/(v*v)
        t=np.array([x0,h*x0+delta] if anchor==0 else [(x0-delta)/h,x0])
        other=t[1-anchor]
        a=shape[1-anchor]
        y=np.sqrt(a/other)
        weight=2*stretch/np.pi*y/other*np.exp(-v*v-y*y)
        if mode=='ratio':
            weight*=t[0]+p
        if not mark:
            return weight
        x=np.sqrt(shape/t)
        return weight*_score(e,c,*t,1.-np.sqrt(np.pi)*x*erfcx(x))
    low,high=e['total_band'] or (0.,np.inf)
    l=max(0.,(low-constant)/slope)
    u=(high-constant)/slope
    if u<=l:
        return 0.
    lo,hi=np.sqrt(shape[anchor]/u),np.sqrt(shape[anchor]/l) if l else np.inf
    val=quad(density,lo,hi,args=(True,),epsabs=2e-12,epsrel=2e-11)[0]
    return val/quad(density,0.,np.inf,args=(False,),epsabs=2e-12,epsrel=2e-11)[0] if cond else val


def predict(inputs,gain):
    return np.array([_one(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=experiment(backgrounds=[0.,0.],offsets=[0.,0.],target_ratio=1.,variances=[.91,.91],normalization='scaled')
    A=1/(16*e['ratio']*.91)
    regular=[_one(dict(e,lock=x),g) for x in ('linear','ratio')]
    true=[A/(np.pi*(2*A)**2),A/(np.pi*(2*A))]
    assert max(abs(x-y) for x,y in zip(regular,true))<3e-12
    analytic=_one(dict(e,lock='reciprocal'),g)
    assert abs(analytic-A/np.pi)<2e-15
    limits=[]
    for width in (1e-3,1e-5,1e-7):
        measured=quad(lambda t:k0(A*width*t),0.,1.,epsabs=2e-12)[0]-np.log(1/width)
        limits.append(measured)
    correction=1+np.log(2/A)-np.euler_gamma
    assert abs(limits[-1]-correction)<2e-10
    q=experiment(lock='reciprocal',relation='bank')
    assert _one(q,g)==_one(dict(q,relation='site'),g)
    return dict(regular_locks_at_equal_scale=regular,reciprocal_leading_coefficient=analytic,
                finite_reciprocal_bessel_constants=limits,analytic_constant_correction=correction)
