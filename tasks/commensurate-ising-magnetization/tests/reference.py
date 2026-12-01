from itertools import product
from math import factorial

import numpy as np
from scipy.integrate import quad
from scipy.special import binom, iv

PARAMETER="gain"
TRUE_PARAMETER=1.087
CALIBRATION_SEED=28317094
NOISE_FRACTION=.0037
INDEX=list(product((0,1),repeat=2))


def arc(size,positive,rate,start,end,limit):
    negative=size-positive
    if limit==-1:
        r=rate*np.sqrt(positive*negative)
        if start!=end:
            return rate*iv(0,2*r)
        active=positive if start else negative
        return rate*rate*active*(iv(1,2*r)/r if r else 1.)
    if not limit or (start+limit)%2!=end:
        return 0.
    h=limit//2
    if limit%2:
        return rate**limit*(positive*negative)**h/factorial(h)**2
    return rate**limit*(positive*negative)**(h-1)*(positive if start else negative)/(factorial(h)*factorial(h-1))


def spin_labels(e,g,restrict):
    for x,y in product(INDEX,repeat=2):
        s=[int(x[1]!=y[0]),int(y[1]!=x[0])]
        if restrict and any(k not in (-1,z) for k,z in zip(e["seam_reads"],s)):
            continue
        amp=np.exp(-g*np.dot(s,e["seam_energy"]))
        yield (x,y),amp


def photo(e,L,first,second,restrict):
    p=e["probe"] if restrict else None
    if p is None:
        return 1.
    view=(first/L[0],second/L[1])[p["arc"]]
    return np.exp(-((view-p["center"])/p["width"])**2/2)


def asymptotic(e,g,restrict):
    counts=[e["split_code"],10-e["split_code"]]
    target=counts[e["anchor"]]
    offset=e["offset"]
    L=np.array(counts)/10
    r=g*np.array(e["rates"])
    wanted=e["wall_reads"] if restrict else [-1,-1]
    result=0.
    for endpoint,W in spin_labels(e,g,restrict):
        if offset==0:
            if any(k not in (-1,0) or a!=b for k,(a,b) in zip(wanted,endpoint)):
                continue
            cap=[counts[j]*endpoint[j][0] for j in (0,1)]
            if sum(cap)==target:
                result+=W*photo(e,L,cap[0]/10,cap[1]/10,restrict)
            continue
        H=target/10
        def density(y):
            p,q=[arc(L[j],x,r[j],*endpoint[j],wanted[j]) for j,x in enumerate((y,H-y))]
            return p*q*photo(e,L,y,H-y,restrict)
        result+=W*quad(density,max(0.,H-L[1]),min(L[0],H),epsabs=2e-12)[0]
        for i in (0,1):
            a,b=endpoint[i]
            if a!=b or wanted[i] not in (-1,0):
                continue
            j=1-i
            residual=target-counts[i]*a
            if residual<0 or residual>counts[j] or (not residual and offset<0) or (residual==counts[j] and offset>0):
                continue
            oriented=[a*L[i],residual/10] if i==0 else [residual/10,a*L[i]]
            result+=W*arc(L[j],residual/10,r[j],*endpoint[j],wanted[j])*photo(e,L,*oriented,restrict)
    return result


def one(e,g):
    if e["observable"]=="reference_wall":
        return e["drive"]*g
    return asymptotic(e,g,True)/asymptotic(e,g,False)


def predict(inputs,gain):
    return np.array([one(e,gain) for e in inputs])


def calibration_inputs():
    return [dict(observable="reference_wall",drive=round(float(t),12)) for t in np.linspace(.273,1.653,83)]


def probe(arc,center,width):
    return dict(arc=arc,center=center,width=width)


def sample(**kw):
    return dict(dict(observable="magnetization_record",split_code=6,anchor=0,offset=1,rates=[.71,1.14],
                     seam_energy=[-.35,-.63],wall_reads=[-1,-1],seam_reads=[-1,-1],probe=None),**kw)


def hidden_inputs():
    island=[sample(offset=d,wall_reads=k,seam_reads=s)
            for d in (-3,-1,0,1,2) for k,s in (([0,2],[1,1]),([2,0],[1,1]),([0,1],[-1,-1]),([1,0],[1,0]))]
    match=[sample(split_code=c,anchor=a,offset=d,wall_reads=k,seam_reads=s,probe=p,rates=[.49,1.28])
           for c,a,d,k,s,p in ((5,0,0,[0,0],[1,1],probe(0,.92,.21)),(5,1,0,[0,0],[-1,-1],probe(1,.31,.22)),
                               (5,0,3,[0,2],[-1,1],probe(1,.84,.33)),(5,1,-1,[2,0],[1,1],probe(0,.91,.18)),
                               (3,0,0,[-1,-1],[1,-1],probe(1,.15,.17)),(6,1,0,[1,1],[-1,-1],None))]
    interior=[sample(split_code=l,anchor=a,offset=d,wall_reads=k,seam_reads=s,probe=p,seam_energy=[.49,-.72])
              for l,a,d in ((3,0,-2),(4,1,2),(7,0,1),(7,1,-3))
              for k,s,p in (([0,-1],[-1,-1],probe(0,.61,.26)),([-1,0],[1,1],probe(1,.21,.31)),
                            ([-1,-1],[0,-1],probe(0,.53,.17)),([1,3],[-1,-1],probe(1,.72,.44)))]
    return dict(minority_domain_positions=island, exact_commensurate_atoms=match, continuous_and_pure_arcs=interior)


def finite(e,g,N):
    L=[e["split_code"]*N//10,N-e["split_code"]*N//10]
    K=L[e["anchor"]]+e["offset"]
    x=np.arange(max(0,K-L[1]),min(L[0],K)+1)
    occupied=[x,K-x]

    def count(k,l,u,start):
        p=(k+1+start)//2
        q=k+1-p
        def choose(y,m):
            return np.where(y>=m,binom(np.maximum(y-1,0),m-1),0.) if m else y==0
        return choose(u,p)*choose(l-u,q)

    totals=[]
    for restrict in (False,True):
        tab=[]
        for i in range(2):
            a={}
            wanted=e["wall_reads"][i] if restrict else -1
            for start,end in INDEX:
                a[start,end]=sum((g*e["rates"][i]/N)**k*count(k,L[i],occupied[i],start)
                                 for k in range(20) if wanted in (-1,k) and (start+k)%2==end)
            tab.append(a)
        value=sum(W*tab[0][x]*tab[1][y] for (x,y),W in spin_labels(e,g,restrict))
        totals.append(np.sum(value*photo(e,L,*occupied,restrict)))
    return totals[1]/totals[0]


def checks():
    g=TRUE_PARAMETER
    keep=sample(offset=2,wall_reads=[0,2],seam_reads=[1,1])
    p=one(keep,g)
    assert p>.013 and one(dict(keep,offset=-2),g)==0.
    e=[keep,sample(split_code=5,anchor=1,offset=-2,wall_reads=[2,0],probe=probe(1,.21,.56)),
       sample(split_code=5,offset=0,wall_reads=[0,0],probe=probe(0,.93,.21))]
    target=predict(e,g)
    n=[180,1420,12000]
    trials=np.array([[finite(x,g,m) for x in e] for m in n])
    diff=np.max(abs(trials-target),axis=1)
    assert diff[-1]<4e-4 and diff[-1]<diff[0]/20,(trials,target)
    return dict(finite_sizes=n,finite_conditional_records=trials.tolist(),limits=target.tolist(),
                allowed_two_wall_island=p,forbidden_offset_sign=0.)
