from math import pi

import numpy as np
from scipy.optimize import minimize_scalar

BOUNDS=(.69,1.31)


def _sector(lo,hi,cut,offsets,shift,select,tracked):
    a,b=offsets
    span0=max(0.,min(hi,cut)-lo)
    span1=max(0.,hi-max(lo,cut))
    acc=0.
    for p in (0,1):
        if select not in (-1,p):
            continue
        q=(p+shift)%2
        first,second=1-2*p,1-2*q
        slow=float(p==0 and q==0)
        a0,b0=(a==0),(b==0)
        if a0 and b0:
            cross=1.
        elif tracked and abs(a)==abs(b):
            cross=.5
        else:
            cross=0.
        fast=(1+first*a0+second*b0+first*second*cross)/4
        acc+=slow*span0+fast*span1
    return acc


def _one(e,gain,tracked=True):
    if e['observable']=='reference_transmission':
        return np.sin(gain*e['drive'])**2
    z=.04+.62*gain*e['resolution']
    band=e['log_band'] or (0.,1.)
    h=2 if e['edge']=='any' else 1
    arg=(z,e['imbalance_ticks'],e['count_shift'])
    raw=_sector(*band,*arg,e['parity'],tracked)
    if e['normalization']=='conditional':
        return float(h/2*raw/_sector(0.,1.,*arg,-1,tracked))
    return float(raw*h/pi**2)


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
