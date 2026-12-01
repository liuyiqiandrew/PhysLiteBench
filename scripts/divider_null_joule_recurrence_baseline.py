import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre

BOUNDS = (.69,1.31)
_N,_W = roots_legendre(54)


def _short(a,b,band):
    left,right = (0.,9.) if band is None else (np.sqrt(a/band[1]),np.sqrt(a/band[0]))
    z = (left+right+(right-left)*_N)/2
    inverse_root = z/np.sqrt(a+b*z*z)
    weight = (right-left)*_W*np.exp(-z*z)*inverse_root/np.sqrt(np.pi)
    return weight,inverse_root**2


def _sector(e,gain,high,read,tracked):
    mode = e['mode']
    if (high and mode=='relative_complement') or (not high and mode=='relative_output'):
        return 0.
    if read and e['region'] not in ('any','high' if high else 'low'):
        return 0.
    open_ = np.array([1,3] if high else [0,2])
    short = np.array([0,2] if high else [1,3])
    scales = gain*np.asarray(e['scales'])
    a = np.pi*scales/4
    bands = e['short_bands'] if read else [None,None]
    (wl,pl),(wr,pr) = [_short(a[j],e['backgrounds'][j],band) for j,band in zip(short,bands)]
    coef = np.sqrt(np.prod(scales[open_]))/4*(1. if mode=='absolute' else 2.)
    if not read:
        return coef*wl.sum()*wr.sum()
    q = np.broadcast_arrays(pl[:,None],pr[None,:])
    p = np.array(q) if tracked else 1/np.array(q)
    probs = []
    for setting in e['settings']:
        v = np.asarray(setting['voltages'])
        stage = p*v[:,None,None]**2
        m = (setting['read']==-1)|(open_==setting['read'])
        probs.append(m[:,None,None]*stage/stage.sum(axis=0))
    x,y = probs
    same = np.sum(x*y,axis=0)
    diff = x[0]*y[1]+x[1]*y[0]
    measure = {'same_arm':same,'same_resistor':same,'different_resistor':diff,'any':same+diff}[e['relation']]
    return float(coef*(wl@measure@wr))


def _one(e,gain,tracked=True):
    if e['observable']=='reference_drop':
        return gain*e['drive']
    value = sum(_sector(e,gain,side,True,tracked) for side in (False,True))
    if e['normalization']=='conditional':
        value /= sum(_sector(e,gain,side,False,tracked) for side in (False,True))
    return value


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
