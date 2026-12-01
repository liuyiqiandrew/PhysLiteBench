from itertools import product
from math import comb, factorial

import numpy as np
from scipy.special import roots_legendre

PARAMETER="gain"
TRUE_PARAMETER=1.089
CALIBRATION_SEED=28316902
NOISE_FRACTION=.0037
_x,_w=roots_legendre(15)


def runs(walls,start):
    plus=(walls+1+start)//2
    return plus,walls+1-plus


def density(l,t,w,s):
    if t<0. or t>l:
        return 0.
    p,q=runs(w,s)
    return t**(p-1)*(l-t)**(q-1)/(factorial(p-1)*factorial(q-1))


def probe_density(total,left,lplus,start,mid,walls):
    answer=0.
    right=total-left
    for n in range(walls+1):
        if (start+n)%2 != mid:
            continue
        m=walls-n
        if n==0:
            answer+=density(right,lplus-left*start,m,mid)
        elif m==0:
            answer+=density(left,lplus-right*mid,n,start)
        else:
            lo,hi=max(0.,lplus-right),min(left,lplus)
            x=(lo+hi)/2+(hi-lo)*_x/2
            val=[density(left,t,n,start)*density(right,lplus-t,m,mid) for t in x]
            answer+=(hi-lo)*(_w@val)/2
    return answer


def histogram(l,f,pos,h,k):
    all_states=np.zeros((2,2))
    filtered=np.zeros((2,2,2))
    for s in (0,1):
        for w in range(1,22):
            t=(s+w)%2
            all_states[s,t]+=density(l,l*f,w,s)*h**w
            if k not in (-1,w):
                continue
            for m in (0,1):
                filtered[s,t,m]+=probe_density(l,l*pos,l*f,s,m,w)*h**w
    return all_states,filtered


def one(e,g):
    if e["observable"]=="reference_wall":
        return e["drive"]*g
    l=e["split"]
    lengths=[l,1-l]
    rates=g*np.array(e["rates"])
    odds=np.exp(-g*np.array(e["seam_energy"]))
    D=[histogram(*p) for p in zip(lengths,e["up_fractions"],e["probe_positions"],rates,e["wall_reads"])]
    total,accepted=0.,0.
    for left,right in product(product(range(2),repeat=2),repeat=2):
        needs=(int(left[1]!=right[0]),int(right[1]!=left[0]))
        coupling=np.prod([odds[i] if present else 1. for i,present in enumerate(needs)])
        total+=coupling*D[0][0][left]*D[1][0][right]
        if any(x not in (-1,n) for x,n in zip(e["seam_reads"],needs)):
            continue
        for x,y in product((0,1),repeat=2):
            if x==y and e["relation"]=="opposite" or x!=y and e["relation"]=="equal":
                continue
            if any(p not in (0,2*s-1) for p,s in zip(e["probe_signs"],(x,y))):
                continue
            accepted+=coupling*D[0][1][(*left,x)]*D[1][1][(*right,y)]
    if e["normalization"]=="conditional":
        return accepted/total
    mass=2*sum(odds[0]**i*odds[1]**j*(np.cosh(rates@lengths) if i==j else np.sinh(rates@lengths))
               for i,j in product((0,1),repeat=2))
    return accepted/mass


def predict(inputs,gain):
    return np.array([one(e,gain) for e in inputs])


def calibration_inputs():
    return [dict(observable="reference_wall",drive=round(float(t),12)) for t in np.linspace(.273,1.656,83)]


def sample(**kw):
    return dict(dict(observable="domain_record",split=.57,rates=[.81,1.16],seam_energy=[.47,-.63],
                     up_fractions=[.43,.57],probe_positions=[.19,.76],seam_reads=[-1,-1],wall_reads=[-1,-1],
                     probe_signs=[0,0],relation="any",normalization="conditional"),**kw)


def hidden_inputs():
    bounded=[sample(wall_reads=k,seam_reads=t,relation=r,probe_positions=p,normalization=n)
             for k,t,p in (([1,1],[0,0],[.17,.21]),([1,2],[1,0],[.76,.28]),([3,2],[0,1],[.19,.78]))
             for r in ("equal","opposite","any") for n in ("conditional","joint")]
    spins=[sample(up_fractions=f,probe_positions=p,seam_energy=h,split=l,seam_reads=t,probe_signs=v,relation=r)
           for f,p,h,l in (([.37,.59],[.22,.78],[.63,-.38],.36),([.23,.74],[.62,.46],[-.57,.73],.67),
                            ([.61,.36],[.72,.19],[.36,.89],.49))
           for t,v,r in (([0,0],[1,1],"equal"),([-1,1],[0,-1],"opposite"),([1,1],[-1,0],"equal"),
                         ([-1,-1],[-1,1],"any"),([0,-1],[0,0],"opposite"))]
    misc=[sample(seam_reads=s,wall_reads=t,normalization=k)
          for s,t in (([0,0],[-1,-1]),([1,0],[-1,-1]),([-1,-1],[0,2]),([-1,-1],[-1,-1]))
          for k in ("joint","conditional")]
    return dict(domain_probe_locality=bounded,seam_conditioned_marker=spins,total_occupancy_weights=misc)


def compositions(total,groups):
    if not groups:
        return int(total==0)
    return comb(total-1,groups-1) if total>=groups else 0


def finite_segment(n,up,k,s):
    p,q=runs(k,s)
    return compositions(up,p)*compositions(n-up,q)


def finite_probe(n,frac,location,w,s,m):
    x=int(location*n)
    up=int(frac*n+.5)
    h=0.
    for j in range(w+1):
        if (s+j)%2!=m:
            continue
        for p in range(x+2):
            h+=finite_segment(x+1,p,j,s)*finite_segment(n-x,up+m-p,w-j,m)
    return h/n**(w-1)


def checks():
    tests=[(.48,.21,3,0,1),(.35,.77,4,1,0),(.66,.43,2,0,1)]
    limit=np.array([probe_density(1.,t,f,s,m,w) for f,t,w,s,m in tests])
    n=[88,480,2660,13800]
    finite=np.array([[finite_probe(k,*x) for x in tests] for k in n])
    last=max(abs(finite[-1]-limit))
    assert last<.0003 and last<max(abs(finite[0]-limit))/20,(finite,limit)
    g=TRUE_PARAMETER
    e=sample(seam_reads=[0,0],wall_reads=[1,1],probe_positions=[.18,.22],relation="equal")
    banned=one(e,g)
    assert banned==0. and one(dict(e,relation="opposite"),g)>.1
    identity=sample()
    pieces=[one(dict(identity,relation=q),g) for q in ("equal","opposite")]
    assert abs(sum(pieces)-1.)<2e-12
    return dict(finite_arc_lengths=n,finite_scaled_marker_counts=finite.tolist(),limit_marker_counts=limit.tolist(),
                forbidden_equal_probe=banned,unrestricted_probe_partition=pieces)
