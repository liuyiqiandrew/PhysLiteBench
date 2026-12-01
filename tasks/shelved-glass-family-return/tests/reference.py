from itertools import combinations, product

import numpy as np
from scipy.integrate import quad
from scipy.special import beta as euler, poch

PARAMETER = "gain"
TRUE_PARAMETER = 1.096
CALIBRATION_SEED = 28316469
NOISE_FRACTION = .0037


def weighted(f, l, r, a, b):
    if l >= r:
        return 0.
    def regular(u):
        x = 1. if l == 0. else u**(a-1)
        y = 1. if r == 1. else (1-u)**(b-1)
        return x*y*f(u)
    return quad(regular,l,r,weight="alg",wvar=(a-1 if l == 0. else 0.,b-1 if r == 1. else 0.),
                epsabs=2e-9,limit=100)[0]/euler(a,b)


def feedback(e, g):
    a,b = [np.sqrt(2*ratio)/(e["beta"]*g) for ratio in e["ratios"]]
    B = np.exp(e["beta"]*e["family_shift"])
    S = 0. if e["site_action"] == "shelve" else np.exp(e["beta"]*e["site_shift"])
    wf = e["old_family_band"] or [0.,1.]
    ws = e["old_site_band"] or [0.,1.]
    nw = e["new_family_band"] or [0.,1.]
    picks = [(i,j) for i,j in product(range(3),repeat=2)
             if all(s in ("any",("tag","sibling","outside")[k]) for k,s in zip((i,j),e["regions"]))]

    def same_family(i,j):
        if i<2 and j<2:
            return 1.
        if i==2 and j==2:
            return poch(1-a,1)/poch(1+a,1)
        return 0.

    def same_site(i,j):
        if i!=j:
            return 0.
        return [1.,poch(1-b,1)/poch(1+b-a,1),poch(1-b,1)/poch(1+a,1)][i]

    rel = e["relation"]
    coefficients = []
    for i,j in picks:
        if rel in ("same_family","different_family"):
            c = same_family(i,j)
        elif rel in ("same_site","different_site"):
            c = same_site(i,j)
        else:
            c = 1.
        coefficients.append(1-c if rel in ("different_family","different_site") else c)

    def at_rest(u):
        w = 1-u
        if w == 0. and ws[0] > 0.:
            return 0.
        l,r = (0.,1.) if w==0. else (max(0.,1-ws[1]/w),min(1.,1-ws[0]/w))
        f0,f1 = B*w*S,B*w*(1-S)
        for slope,base in (((1-nw[0])*f1,(1-nw[0])*f0-nw[0]*u),
                           (-(1-nw[1])*f1,nw[1]*u-(1-nw[1])*f0)):
            if slope > 0.:
                l=max(l,-base/slope)
            elif slope < 0.:
                r=min(r,-base/slope)
            elif base < 0.:
                return 0.

        def gated(v):
            parts=np.array([B*S*w*(1-v),B*w*v,u])
            total=sum(parts)
            portions=parts/total if total>0. else [0.,1.,0.]
            return sum(c*portions[i]*portions[j] for (i,j),c in zip(picks,coefficients))

        cuts = [l,r]
        if f1>0:
            cross = (u+f0)/f1
            if l<cross<r:
                cuts = [l,cross,r]
        return sum(weighted(gated,x,y,b-a,1-b) for x,y in zip(cuts,cuts[1:]))

    # In coordinates (original family mass, original site mass), all gates are linear.
    boundaries = [(0,1,-ws[0]),(0,1,-ws[1]),(0,1,0),(1,-1,0)]
    for t in nw:
        p = B*(1-t)
        boundaries.append((p+t,p*(S-1),-t))
    vertices = []
    for p,q in combinations(boundaries,2):
        mat=np.array([p[:2],q[:2]])
        if abs(np.linalg.det(mat))>1e-14:
            w,_=np.linalg.solve(mat,[-p[2],-q[2]])
            if wf[0]<w<wf[1]:
                vertices.append(1-w)
    cuts=sorted({1-wf[1],1-wf[0],*vertices})
    return sum(weighted(at_rest,l,r,a,1-a) for l,r in zip(cuts,cuts[1:]))


def one(e,g):
    if e["observable"]=="warm_energy":
        return -g**2*e["beta"]*sum(e["variances"])
    return feedback(e,g)


def predict(inputs,gain):
    return np.array([one(e,gain) for e in inputs])


def calibration_inputs():
    return [dict(observable="warm_energy",ratios=[.24,.54],variances=[round(float(v),12),1.01],beta=round(float(t),12))
            for v in np.linspace(.571,1.247,11) for t in np.linspace(.089,.329,8)]


def sample(**kw):
    return dict(dict(observable="feedback_record",ratios=[.23,.54],variances=[.86,1.12],beta=2.13,
                     family_shift=.52,site_shift=-.38,site_action="shift",old_family_band=None,
                     old_site_band=None,new_family_band=None,regions=["any","any"],relation="any"),**kw)


def hidden_inputs():
    gates = [sample(old_family_band=w,old_site_band=p,new_family_band=z,site_action=action,
                    family_shift=h,site_shift=s,regions=regions,relation=r)
             for w,p,z,action,h,s in (([.25,.91],[.16,.54],[.43,.87],"shift",.47,-.42),
                                      ([.44,.88],[.12,.65],[.32,.77],"shelve",.73,.2),
                                      ([.17,.93],[.24,.83],[.43,.99],"shift",-.31,.9))
             for regions,r in ((["any","any"],"any"),(["sibling","sibling"],"same_site"),
                               (["outside","outside"],"same_family"),(["tag","sibling"],"same_family"),
                               (["any","outside"],"different_family"),(["tag","tag"],"same_site"))]
    recurrence = [sample(regions=regions,relation=r,ratios=k,beta=t,site_shift=shift,family_shift=-.28)
                  for regions,r in ((["sibling","sibling"],"same_site"),(["outside","outside"],"same_site"),
                                    (["any","any"],"different_site"),(["tag","any"],"same_family"))
                  for k,t,shift in (([.16,.63],1.86,-.78),([.29,.47],2.31,.41),([.27,.51],2.05,0.))]
    removed = [sample(site_action="shelve",old_family_band=[.2,.87],old_site_band=[.29,.73],new_family_band=z,
                      regions=regions,relation=r,family_shift=shift)
               for z,shift in ((None,-.54),([.51,.91],.66),([.24,.68],.27))
               for regions,r in ((["tag","any"],"any"),(["any","sibling"],"same_family"),(["any","any"],"same_site"))]
    return dict(prepared_and_modified_bands=gates, identity_after_feedback=recurrence, shelved_site_events=removed)


def checks():
    g=TRUE_PARAMETER
    e=sample(family_shift=0.,site_shift=0.)
    a,b = [np.sqrt(2*r)/(g*e["beta"]) for r in e["ratios"]]
    exact_tag=poch(1-a,2)/poch(1,2)*poch(1-b,2)/poch(1-a,2)
    exact_outside=poch(a,2)/poch(1,2)*poch(1-b,1)/poch(1+a,1)
    R=[one(dict(e,regions=[r,r],relation="same_site"),g) for r in ("tag","outside")]
    assert np.allclose(R,[exact_tag,exact_outside],atol=3e-8,rtol=0.)
    k=sample(family_shift=-.35,site_action="shelve",old_family_band=[.29,.86],old_site_band=[.19,.69],new_family_band=[.23,.81])
    h=one(k,g)
    q=[one(dict(k,relation=r),g) for r in ("same_family","different_family")]
    assert abs(sum(q)-h)<3e-8 and one(dict(k,regions=["tag","any"]),g)==0.
    return dict(independent_partition_moments=[exact_tag,exact_outside],no_feedback_recurrence=R,
                shelved_family_split=q,selected_gate_mass=h)
