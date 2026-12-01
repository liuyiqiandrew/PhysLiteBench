import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import betainc, erfcx, ndtr, ndtri
from scipy.stats import qmc

BOUNDS = (.69, 1.31)
POINT = qmc.Sobol(4, scramble=True, seed=342061).random_base2(16).T
NORMAL = -ndtri(POINT/2)
GX, GW = leggauss(44)


def arm_power(total, extra, bridge):
    g, h, j, k = 1 / (total + np.asarray(extra)[:, None])
    middle = 1 / bridge
    determinant = (g+h)*(j+k) + middle*(g+h+j+k)
    V = ((middle+j+k)*g + middle*j) / determinant
    W = ((middle+g+h)*j + middle*g) / determinant
    currents = np.array([g*(1-V), h*V, j*(1-W), k*W])
    power = currents**2*total
    return power/power.sum(axis=0)


def conditional_repeat(zeta, band):
    if band is None:
        return 1 - np.sqrt(np.pi*zeta)*erfcx(np.sqrt(zeta))
    a, b = band
    lo = np.minimum(np.sqrt(zeta*a/(1-a)), 10.)
    hi = np.full_like(zeta, 10.) if b == 1 else np.minimum(np.sqrt(zeta*b/(1-b)), 10.)
    t = (lo+hi)[:, None]/2 + (hi-lo)[:, None]*GX/2
    u = t*t
    weighted = (u/(zeta[:, None]+u))*np.exp(-u)
    return (hi-lo)*(weighted @ GW)/np.sqrt(np.pi)


def _one(e, gain, couple=True):
    if e["observable"] == "reference_resistance":
        return gain*e["setting"]
    scale = np.pi*gain*np.asarray(e["scales"])
    initial = scale[:, None]/(2*NORMAL**2)
    band = e["fraction_band"]
    total_band = e["total_band"]
    result = 0.
    arms = range(4) if e["arm"] == -1 else (e["arm"],)
    for arm in arms:
        total = initial
        z = NORMAL[arm]
        mass = 1.
        if total_band is not None:
            lo, hi = total_band
            cdf = 2*ndtr(-np.sqrt(scale[arm]/(2*hi)))
            tail = 2*ndtr(-np.sqrt(scale[arm]/(2*lo)))
            mass = cdf-tail
            z = -ndtri((cdf-mass*POINT[arm])/2)
            total = initial.copy()
            total[arm] = scale[arm]/(2*z*z)
        P, Q = [arm_power(total, series, bridge)[arm] for series, bridge in zip(e["series"], e["bridge"])]
        probability = P*Q
        if e["relation"] == "resistor":
            if couple:
                probability *= conditional_repeat(z*z/2, band)
            else:
                limits = band if band is not None else [0.,1.]
                probability *= np.diff(betainc(1.5,.5,limits))[0]/2
        result += mass*probability.mean()
    return float(result)


def _response(experiments, gain):
    return np.array([_one(e, gain, couple=False) for e in experiments], dtype=float)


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
