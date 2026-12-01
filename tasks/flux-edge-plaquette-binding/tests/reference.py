import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import qmc

PARAMETER="gain"
TRUE_PARAMETER=1.072
CALIBRATION_SEED=28316052
NOISE_FRACTION=.0037
POINTS=qmc.Sobol(d=2,scramble=True,seed=289213).random_base2(17)
_xi,_wi=roots_legendre(23)


def clip(vertices,a,b):
    if not vertices:
        return vertices
    result=[]
    for x,y in zip(vertices[-1:]+vertices[:-1],vertices):
        v,w=a@x-b,a@y-b
        if (v>0)!=(w>0):
            result.append((w*x-v*y)/(w-v))
        if w<=0:
            result.append(y)
    return result


def phases(e,band=None):
    width0,width1,_=e["widths"]
    lo,hi=band if band is not None else (-width0,width0)
    a,b=max(lo,-width0),min(hi,width0)
    if a>=b:
        return 0.,0.
    corners=[np.array([x,y]) for x,y in ((a,-width1),(b,-width1),(b,width1),(a,width1))]
    side=e["side"]
    mismatch=e["mismatch"]
    cut=clip(corners,np.full(2,side),-side*mismatch)
    if len(cut)<3:
        area=0.
    else:
        path=np.asarray(cut)
        area=abs(path[:,0]@np.roll(path[:,1],1)-path[:,1]@np.roll(path[:,0],1))/2
    fixed=e["alignment"]
    if e["mode"]=="align" and side*(fixed+mismatch)<=0:
        span=max(0.,min(b,fixed+width1)-max(a,fixed-width1))
    else:
        span=0.
    return area/(2*np.pi)**2,span/(2*np.pi)


def cone(mu,sig,s,points):
    f0=ndtr(-mu[0]/sig[0])
    x=mu[0]+sig[0]*ndtri(f0+(1-f0)*points[:,0])
    f1=ndtr((np.maximum(0.,s-x)-mu[1])/sig[1])
    y=mu[1]+sig[1]*ndtri(f1+(1-f1)*points[:,1])
    thresholds=np.vstack([np.zeros_like(x),s-x,s-y,2*s-x-y]).max(axis=0)
    f2=ndtr((mu[2]-thresholds)/sig[2])
    return (1-f0)*np.mean((1-f1)*f2)


def response(e,gain,points=POINTS):
    if e["observable"]=="warm_energy":
        return -gain**2*e["variance"]*e["inverse_temperature"]
    sig=gain*np.sqrt(e["variances"])
    c=np.sqrt(2*e["ratio"])/gain
    s=e["narrow"]/c
    bare,aligned=phases(e)
    if bare==0. and aligned==0.:
        return 0.
    power,weights=[],[]
    for j,(a,b) in zip((0,2),e["windows"]):
        t=.5*((b-a)*_xi+b+a)
        power.append(np.exp(-c*t))
        weights.append(.5*(b-a)*_wi*np.exp(c*t)/(sig[j]*np.sqrt(2*np.pi)))
    x,y=power[0][:,None],power[1][None,:]
    proba=np.ones((len(x),y.size))
    for stage in e["settings"]:
        f=c*np.array(stage["fields"])-stage["detune"]
        mu=sig**2*f
        scale=np.exp(.5*(sig*f)**2)
        tails=scale*ndtr((mu-s)/sig)
        normal=np.prod(scale)*cone(mu,sig,s,points)
        factors=[normal,tails[1]*tails[2]*x,tails[0]*tails[1]*y]
        pair=tails[1]*np.exp(-s*stage["detune"]-c*stage["offset"])*x*y
        read=stage["read"]
        cut,cut_pair=phases(e,read["band"])
        valid=[read["region"] in ("any",name) for name in ("ordinary","left","right","both")]
        accepted=cut*sum(w*f for w,f in zip(valid[:3],factors))+valid[3]*cut_pair*pair
        normalizer=bare*sum(factors)+aligned*pair
        proba *= accepted/normalizer
    a,b=weights
    return float(a@proba@b)


def predict(inputs,gain):
    return np.array([response(e,gain) for e in inputs])


def calibration_inputs():
    return [dict(observable="warm_energy",variance=float(v),inverse_temperature=float(b))
            for v in np.linspace(.528,1.271,12) for b in np.linspace(.089,.337,8)]


def tap(region="any",band=None,**kw):
    return dict(dict(fields=[.34,-.53,.41],detune=.36,offset=-.24,read=dict(region=region,band=band)),**kw)


def sample(**kw):
    return dict(dict(observable="plaquette_record",variances=[.83,.95,1.11],ratio=.59,
                     widths=[.72,.91,.59],narrow=.88,wide=.38,side=1,mismatch=.38,alignment=-.38,
                     windows=[[-.73,.76],[-.82,.51]],mode="align",settings=[tap(),tap(detune=-.42,offset=.24)]),**kw)


def hidden_inputs():
    edge=[sample(side=j,mismatch=m,mode="raw",settings=[tap("ordinary",band),tap("left")])
          for j in (-1,0,1) for m in (-.37,.63) for band in ([-.61,-.1],[.21,.71])]
    pin=[sample(side=s,alignment=a,settings=[tap("both",band),tap("any",None,detune=-.61)])
         for s in (-1,1) for a in (-.56,-.38,.48) for band in (None,[-.52,.08])]
    reuse=[sample(mode=mismatch,side=side,alignment=anchor,settings=[tap("ordinary",None,fields=f),tap("right",[-.62,.49])])
           for mismatch in ("raw","align") for side in (-1,1) for anchor,f in ((-.59,[.83,-.42,-.31]),(.47,[-.61,.25,.78]))]
    return dict(scaled_flux_edge_volume=edge,fixed_closing_drop=pin,
                ordinary_projection_and_single_pins=reuse,warm_single_catalogue=calibration_inputs()[::14])


def finite_phase(e,N):
    w0,w1,w2=e["widths"]
    narrow,wide=np.exp(-np.array([e["narrow"],e["wide"]])*np.sqrt(N))
    x=(np.arange(1300)+.5)/1300
    a=w0*(2*x-1)
    b=w1*(2*x-1)
    close=-narrow*(a[:,None]+b[None,:])
    center=e["side"]*w2*wide+e["mismatch"]*narrow
    delta=(close-center+np.pi)%(2*np.pi)-np.pi
    keeps=np.mean(abs(delta)<=w2*wide)
    measure=keeps*4*w0*w1/(2*np.pi)**2
    return measure


def checks():
    e=sample()
    _,anchor=phases(e)
    finite_setting=sample(widths=[.72,.91,.43],wide=.58,narrow=.68)
    exact,_=phases(finite_setting)
    n=[4,32,128,384]
    finite=[finite_phase(finite_setting,N) for N in n]
    assert abs(finite[-1]-exact)<5e-5 and abs(finite[-1]-exact)<abs(finite[0]-exact)
    assert anchor>0 and phases(dict(e,alignment=-.379))[1]==0.
    dens=qmc.Sobol(d=2,scramble=True,seed=99813).random_base2(19)
    cases=[sample(settings=[tap("ordinary",[-.55,.45]),tap("ordinary")]),
           sample(settings=[tap("both"),tap("right")])]
    base=predict(cases,TRUE_PARAMETER)
    larger=np.array([response(f,TRUE_PARAMETER,dens) for f in cases])
    assert np.max(abs(base-larger))<7e-6,(base,larger)
    return dict(finite_phase_sizes=n,scaled_finite_phase_volumes=finite,polygon_phase_volume=exact,
                exact_endpoint_alignment_volume=anchor,reference_records=base.tolist(),
                denser_randomized_quadrature=larger.tolist())
