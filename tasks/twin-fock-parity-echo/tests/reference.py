from math import log, pi, sin, sqrt

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammaln

PARAMETER='gain'
TRUE_PARAMETER=1.103
CALIBRATION_SEED=30506429
NOISE_FRACTION=.0037


def record(**kw):
    d=dict(observable='parity_record',resolution=.73,imbalance_ticks=[7,-7],count_shift=0,parity=-1,edge='any',
           log_band=None,normalization='conditional')
    return {**d,**kw}


def calibration_inputs():
    return [dict(observable='reference_transmission',drive=round(.17+.86*(i+.25)/52,12)) for i in range(52)]


def hidden_inputs():
    same,contrast,edges=[],[],[]
    for i in range(14):
        d=3+i%11
        same.append(record(resolution=.16+.065*i,imbalance_ticks=[d,d if i%2 else -d],
                           count_shift=(-3,-2,1,2,0)[i%5],parity=(0,-1,1,-1)[i%4],edge=('any','low','any','high')[i%4],
                           log_band=[.1+.052*i,.93+.004*i] if i%3==0 else None,
                           normalization=('conditional','coefficient','conditional')[i%3]))
        contrast.append(record(resolution=1.07-.062*i,imbalance_ticks=[0 if i%3 else d,1+(i*7)%16],
                               count_shift=(-3,0,3,-2)[i%4],parity=(1,-1,0)[i%3],edge=('low','high','any')[i%3],
                               log_band=[0.,.41+.042*i] if i%2 else None,
                               normalization=('coefficient','conditional')[i%2]))
        if i<11:
            p=[0,0] if i%3==0 else [7+i,7+i if i%3==1 else -9+i]
            edges.append(record(resolution=.22+.071*i,imbalance_ticks=p,count_shift=2-i%5 if i%3 else -2,
                                parity=(-1,0,1)[i%3],edge='any',log_band=[.35+.04*i,.95+.004*i],
                                normalization='coefficient'))
    return dict(resolved_parity_keeps_the_shared_phase=same,unbalanced_copy_and_different_imbalance=contrast,
                logarithmic_edge_and_count_shift_parity=edges)


def _groups(e,g,p,band):
    a,b=band
    z=2*(.52+.31*g*e['resolution'])-1.
    sizes=max(0.,min(b,z)-a),max(0.,b-max(a,z))
    q=(p+e['count_shift'])%2
    n,m=e['imbalance_ticks']
    clock=2*pi*np.arange(192)/192
    P=np.cos(n*clock)**2 if p==0 else np.sin(n*clock)**2
    Q=np.cos(m*clock)**2 if q==0 else np.sin(m*clock)**2
    return sizes[0]*float(p==q==0)+sizes[1]*float(np.mean(P*Q))


def _answer(e,g):
    if e['observable']=='reference_transmission':
        return sin(g*e['drive'])**2
    band=e['log_band'] or [0.,1.]
    selected=[0,1] if e['parity']==-1 else [e['parity']]
    count=(2. if e['edge']=='any' else 1.)
    score=sum(_groups(e,g,p,band) for p in selected)*count
    if e['normalization']=='conditional':
        return float(score/(2*sum(_groups(e,g,p,(0.,1.)) for p in (0,1))))
    return float(score/pi**2)


def _balanced(N):
    i=np.arange(N+1,dtype=float)
    log_c=gammaln(2*i+1)-2*gammaln(i+1)
    return np.exp(log_c+log_c[::-1]-N*log(4.))


def _literal(N,d,zeta):
    sym=_balanced(N)
    coeff=np.sqrt(sym)*(-1.)**np.arange(N+1)
    j=np.arange(2*N)
    amp=np.sqrt((j+1)*(2*N-j))
    G=diags([-amp,amp],[-1,1],format='csr')
    V=np.zeros(2*N+1)
    V[::2]=coeff
    return expm_multiply(G*(d*N**(-zeta)),V,traceA=0.)**2


def predict(inputs,gain):
    return np.array([_answer(e,gain) for e in inputs])


def checks():
    g=TRUE_PARAMETER
    N=(512,8192,131072)
    raw=[n*np.sum(_balanced(n)**2) for n in N]
    slope=(raw[-1]-raw[-2])/log(N[-1]/N[-2])
    assert abs(slope*pi**2/2-1)<.002,(raw,slope)
    z=.78
    d=.8
    U=1.25
    angle=2*d*sqrt(2*U)
    ideal=[np.cos(angle)**2,np.sin(angle)**2]
    phases=[]
    for n in (1024,8192,65536):
        v=_literal(n,d,z)
        assert abs(v.sum()-1.)<4e-9
        m=2*int(U*n**(2*z-1)/2)
        row=[v[k]*pi*sqrt(n*k/2) for k in (m,m+1)]
        phases.append(row)
    assert np.max(abs(np.asarray(phases[-1])-ideal))<.015,(phases,ideal)
    return dict(finite_balanced_tie_N_times_probability=raw,logarithmic_balanced_tie_slope=slope,
                exact_Fock_edge_rotations=phases,edge_rotation_limits=ideal)
