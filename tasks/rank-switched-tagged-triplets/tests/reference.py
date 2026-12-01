from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import ndtr,roots_legendre

PARAMETER='gain'
TRUE_PARAMETER=1.098
CALIBRATION_SEED=24733971
NOISE_FRACTION=.0037
_norm=np.sqrt(2*np.pi)
_B,_W=roots_legendre(33)
_U,_V=(_B+1)/2,_W/2


def setting(rule='chain',offsets=(0,0),fields=(.42,-.39,.27),boosts=(.31,-.48,.62),detune=-.36,read=(-1,-1,-1)):
    return dict(rule=rule,offsets=list(offsets),fields=list(fields),boosts=list(boosts),detune=detune,read=list(read))


def experiment(a=None,b=None,**kw):
    e=dict(observable='triplet_record',normalization='joint',ratio=.54,variances=[.66,1.12,.83],port_cost=.74,
           windows=[[-.73,.82],[-.54,.78],[-.42,.93]],relation='any',
           settings=[a or setting(),b or setting('sum',(0,),(-.43,.51,-.32),(-.34,.57,.41),.43)])
    e.update(kw)
    return e


def calibration_inputs():
    return [dict(observable='warm_energy',variance=round(float(v),12),inverse_temperature=round(float(t),12))
            for v in np.linspace(.567,1.235,8) for t in np.linspace(.091,.329,8)]


def hidden_inputs():
    a=[experiment(setting('chain',q,read=s),setting('sum',(1,),(-.61,.52,.39),(.44,.34,-.57),.41,read=r),relation=k)
       for q,s,r,k in (((1,0),(0,1,1),(-1,-1,-1),'shared_label'),((1,0),(1,0,1),(-1,-1,-1),'shared_label'),
                       ((1,0),(1,1,0),(1,1,0),'any'),((1,1),(1,0,1),(1,0,1),'same_tag_set'),
                       ((1,1),(0,1,1),(-1,-1,-1),'any'),((0,-2),(1,1,0),(-1,-1,-1),'shared_label'),
                       ((0,-2),(1,1,1),(-1,-1,-1),'any'),((0,0),(1,1,1),(-1,-1,-1),'shared_label'),
                       ((-2,2),(1,0,1),(1,0,1),'any'),((2,-1),(-1,0,0),(-1,0,0),'same_tag_set'))]
    b=[experiment(setting('chain',(0,0),f,(.53,-.66,.34),d,read=x),
                  setting('sum',(0,),h,(-.37,.53,.31),-d,read=y),port_cost=p,ratio=r,variances=v,relation=k,
                  normalization='conditional')
       for p,r,v,f,h,d in ((1.06,.38,[.60,1.13,.74],(.65,.74,-.42),(-.46,.68,-.61),.71),
                           (.91,.66,[1.18,.57,.79],(-.72,-.67,.78),(.58,-.52,.81),-.63),
                           (.49,.54,[.97,.64,1.20],(.51,-.59,.53),(-.71,.58,.68),.61))
       for x,y,k in (((0,0,0),(0,0,0),'any'),((0,0,0),(-1,0,0),'shared_label'),
                     ((-1,0,0),(0,-1,0),'any'),((0,-1,-1),(0,0,-1),'same_tag_set'),
                     ((-1,0,0),(-1,0,0),'shared_label'))]
    for d in (.10,.84,-.63):
        s=setting('chain',(0,0),(-.85,.87,-.85),(-.87,-.87,-.87),d,read=(0,0,0))
        b.append(experiment(s,s,ratio=.37,variances=[.57,1.24,.57],port_cost=1.05,normalization='conditional'))
    c=[experiment(setting(a,q,(-.42,.76,.27),(-.83,.72,.48),.81),
                  setting(b,r,(.75,-.73,.58),(.81,-.57,-.43),-.86),windows=w,relation=k)
       for a,b,q,r,w in (('chain','sum',(0,0),(0,),[[-.79,.74],[-.58,.98],[-.48,.61]]),
                         ('chain','chain',(1,0),(0,1),[[-1.27,.42],[-.83,.71],[-.72,.82]]),
                         ('sum','chain',(-2,),(0,0),[[-.81,.49],[-.89,.65],[-1.08,.48]]))
       for k in ('any','same_tag_set','shared_label','same_triplet')]
    return dict(compatible_frozen_addresses=a,projected_pair_costs=b,switched_tag_identity=c)


@lru_cache(maxsize=256)
def _enumerate_solutions(rule,offsets,free,K=7):
    count=0
    rhs=tuple(x%K for x in offsets)
    for seq in product(range(K),repeat=len(free)):
        bins=[0,0,0]
        for j,arg in zip(free,seq):
            bins[j]=arg
        a,b,c=bins
        got=((a+b+c)%K,) if rule=='sum' else ((a+b)%K,(b+c)%K)
        count+=int(got==rhs)
    return count


def _quadrature(sd,tilt,r,rule):
    dim=len(sd)
    if dim==0:
        return 1.
    var=sd*sd
    def tail(i,x):
        return np.exp(var[i]*tilt[i]**2/2)*ndtr((var[i]*tilt[i]-x)/sd[i])
    def gaussian(i,x):
        return np.exp(tilt[i]*x-.5*(x/sd[i])**2)/(_norm*sd[i])
    if dim==1:
        return tail(0,r)
    if dim==2 and rule=='chain':
        return tail(0,r)*tail(1,r)
    threshold=r if rule=='sum' else 2*r
    orthant=np.prod([tail(i,0.) for i in range(dim)])
    row=threshold*_U[:,None]
    room=threshold-row
    if dim==2:
        away=threshold*(_V @ (gaussian(0,row)*(tail(1,0.)-tail(1,room))).ravel())
        return orthant-away
    col=room*_U[None,:]
    outside=gaussian(0,row)*gaussian(1,col)*(tail(2,0.)-tail(2,room-col))*room
    result=orthant-threshold*(_V @ outside @ _V)
    if rule=='chain':
        row=r*_U[:,None]
        room=r-row
        col=room*_U[None,:]
        for k in range(3):
            i,j=[i for i in range(3) if i!=k]
            pair_bad=gaussian(i,row)*gaussian(j,col)*tail(k,2*r-row-col)*room
            result-=r*(_V @ pair_bad @ _V)
    return result


def _discrete_phase(s,c,sd,r,points):
    rule=s['rule']
    offsets=tuple(s['offsets'])
    h=c*np.asarray(s['fields'])-s['detune']
    population={}
    for code in range(8):
        live=tuple(i for i in range(3) if not (code>>i)&1)
        count=_enumerate_solutions(rule,offsets,live)
        if not count:
            continue
        rank=len(live)-{1:0,7:1,49:2,343:3}[count]
        q=len(offsets)-rank
        dims=np.asarray(live,dtype=int)
        free=_quadrature(sd[dims],h[dims],r,rule)
        tags=np.exp(sum(c*(s['fields'][i]*r+s['boosts'][i]-points[i]) for i in range(3) if i not in live))
        population[code]=free*np.exp(-s['detune']*q*r)*tags
    z=sum(population.values())
    return {k:v/z for k,v in population.items() if all(x in (-1,(k>>j)&1) for j,x in enumerate(s['read']))}


def _answer(e,gain):
    if e['observable']=='warm_energy':
        return -gain**2*e['variance']*e['inverse_temperature']
    c=np.sqrt(2*e['ratio'])/gain
    s=np.sqrt(e['variances'])*gain
    r=e['port_cost']/c
    grid=[]
    w=[]
    for i,(lo,hi) in enumerate(e['windows']):
        iv=lo+(hi-lo)*_U
        shape=[1,1,1];shape[i]=-1
        grid.append(iv.reshape(shape))
        intensity=np.exp(c*iv-.5*(r/s[i])**2)*(hi-lo)*_V/(_norm*s[i])
        rate=sum(intensity)
        w.append(intensity*np.exp(-rate) if e['normalization']=='joint' else intensity/rate)
    left,right=[_discrete_phase(stage,c,s,r,grid) for stage in e['settings']]
    kind=e['relation']
    if kind=='any':
        combined=sum(left.values())*sum(right.values())
    elif kind=='same_tag_set':
        combined=sum(left[k]*right[k] for k in left.keys()&right.keys())
    elif kind=='same_triplet':
        combined=left.get(7,0.)*right.get(7,0.)
    else:
        combined=sum(u*v for i,u in left.items() for j,v in right.items() if i&j)
    n=len(_V)
    return float(np.einsum('ijk,i,j,k->',np.broadcast_to(combined,(n,n,n)),*w))


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    e=experiment()
    c=np.sqrt(2*e['ratio'])/g
    sd=g*np.sqrt(e['variances'])
    threshold=e['port_cost']/c
    t=np.array([-.37,.49,-.63])
    mass=_quadrature(sd,t,threshold,'chain')
    cone=_quadrature(sd,t,2*threshold,'sum')
    assert 0.<mass<cone-.007
    exact=_enumerate_solutions('chain',(1,0),(0,),12),_enumerate_solutions('chain',(1,0),(1,),12)
    assert exact==(1,0)
    assert all(_enumerate_solutions('chain',(-2,1),p,12)==1 for p in ((0,1),(0,2),(1,2)))
    assert _enumerate_solutions('chain',(-2,1),(0,1,2),12)==12
    assert _enumerate_solutions('sum',(-2,),(0,1,2),12)==144
    atoms=hidden_inputs()['compatible_frozen_addresses']
    a,b=_answer(atoms[0],g),_answer(atoms[1],g)
    assert a>.0009 and b==0.
    same=_answer(dict(e,relation='same_triplet'),g)
    shared=_answer(dict(e,relation='shared_label'),g)
    prep=_answer(e,g)
    assert 0<same<shared<prep
    return dict(projected_chain_bulk=mass,total_only_bulk=cone,exact_modular_port_checks=7,
                allowed_one_free_overlap=a,forbidden_one_free_overlap=b,tag_preparation_probability=prep,
                shared_label_probability=shared,full_tagged_triplet_probability=same)
