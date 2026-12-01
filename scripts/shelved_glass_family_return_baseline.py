import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betainc, betaincinv, roots_legendre

BOUNDS = (.69, 1.31)
_x,_w = roots_legendre(44)
_x,_w = (_x+1)/2,_w/2
_regions = ("tag","sibling","outside")


def gate_points(e, family, site):
    fband = e["old_family_band"] or [0.,1.]
    sband = e["old_site_band"] or [0.,1.]
    nband = e["new_family_band"] or [0.,1.]
    lo,hi = fband
    possible = list(sband)
    for z in nband:
        if not 0. < z < 1.:
            continue
        p = z/(1-z)/family
        possible.extend([p/(p+1),p/(p+site)])
        possible.extend([(p-(site-1)*s)/(1+p) for s in sband])
    return [lo,*sorted({v for v in possible if lo < v < hi}),hi]


def child_ranges(e, w, rest, family, site):
    lo,hi = e["old_site_band"] or [0.,1.]
    l,r = np.maximum(0.,lo/w),np.minimum(1.,hi/w)
    if e["new_family_band"] is not None:
        p,q = e["new_family_band"]
        if site == 1.:
            new = family*w/(family*w+rest)
            r = np.where((p <= new)&(new <= q),r,l)
        else:
            a = p/(1-p)*rest/(family*w) if p != 1. else np.full_like(w,np.inf)
            b = q/(1-q)*rest/(family*w) if q != 1. else np.full_like(w,np.inf)
            u,v = (a-1)/(site-1),(b-1)/(site-1)
            l,r = np.maximum(l,np.minimum(u,v)),np.minimum(r,np.maximum(u,v))
    return np.clip(l,0.,1.),np.clip(r,0.,1.)


def read_matrix(e, a,b, tracked):
    internal = -a if tracked else 0.
    choose = np.array([[x in (r,"any") for r in _regions] for x in e["regions"]])
    family = np.array([[1,1,0],[1,1,0],[0,0,(1-a)/(1+a)]])
    site = np.diag([1.,(1-b)/(1+b+internal),(1-a)/(1+a)*(1-b)/(1+internal)])
    all_pairs = np.ones((3,3))
    gates = {"same_site":site,"different_site":all_pairs-site,"same_family":family,
             "different_family":all_pairs-family,"any":all_pairs}
    return gates[e["relation"]]*choose[0,:,None]*choose[1,None,:]


def _one(e,gain,tracked=True):
    if e["observable"]=="warm_energy":
        return -gain**2*e["beta"]*sum(e["variances"])
    a,b = np.sqrt(2*np.asarray(e["ratios"]))/(gain*e["beta"])
    family = np.exp(e["beta"]*e["family_shift"])
    site = 0. if e["site_action"]=="shelve" else np.exp(e["beta"]*e["site_shift"])
    first,other = 1-b,b-a if tracked else b
    matrix = read_matrix(e,a,b,tracked)
    edges = betainc(1-a,a,gate_points(e,family,site))
    if not matrix.any():
        return 0.
    total = 0.
    for left,right in zip(edges,edges[1:]):
        if left >= right:
            continue
        q = left+(right-left)*_x
        w = betaincinv(1-a,a,q)
        rest = betaincinv(a,1-a,(1-right)+(right-left)*(1-_x))
        l,r = child_ranges(e,w,rest,family,site)
        lower,upper = betainc(first,other,l),betainc(first,other,r)
        size = np.maximum(0.,upper-lower)
        p = betaincinv(first,other,lower[:,None]+size[:,None]*_x)
        tagged = family*site*w[:,None]*p
        remaining = betaincinv(other,first,(1-np.maximum(lower,upper))[:,None]+size[:,None]*(1-_x))
        siblings = family*w[:,None]*remaining
        outside = np.broadcast_to(rest[:,None],p.shape)
        masses = np.stack((tagged,siblings,outside),axis=-1)
        shares = masses/masses.sum(axis=-1,keepdims=True)
        score = np.einsum("...i,ij,...j->...",shares,matrix,shares)
        total += (right-left)*float(_w @ (size*(score@_w)))
    return total


def _response(inputs,gain):
    return np.array([_one(e,gain,tracked=False) for e in inputs])


class Model:
    def fit(self, records):
        inputs = [r["input"] for r in records]
        measured = np.array([r["value"] for r in records])
        sigma = np.array([r["sigma"] for r in records])
        def chi2(parameter):
            residual = (_response(inputs, parameter) - measured) / sigma
            return residual @ residual
        result = minimize_scalar(chi2, bounds=BOUNDS, method="bounded",
                                 options={"xatol": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        self.gain = float(result.x)
        return self

    def predict(self, experiments):
        return _response(experiments, self.gain)
