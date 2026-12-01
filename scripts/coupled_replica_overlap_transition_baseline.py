import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erfcx, ndtr

BOUNDS = (.69, 1.31)


def probability_mass(V, h, lo, hi):
    if hi <= lo:
        return 0.
    s = np.sqrt(V)
    change = h * V
    if lo > change:
        value = ndtr((change-lo)/s)-ndtr((change-hi)/s)
    else:
        value = ndtr((hi-change)/s)-ndtr((lo-change)/s)
    return np.exp(V*h*h/2)*value


def cone(F, L, k, h, lo, hi):
    def section(y):
        minimum = max(0., -y)
        return np.exp(h*y-y*y/(2*L))/(np.sqrt(2*np.pi*L))*probability_mass(F, k, minimum, np.inf)
    return sum(quad(section, a, b, epsabs=1e-12)[0]
               for a, b in ((lo, min(hi, 0.)), (max(lo, 0.), hi)) if b > a)


def _one(e, gain, resolve=True):
    F, L = gain**2 * np.asarray(e["variances"])
    if e["observable"] == "warm_calorimeter":
        return -(F+L)*e["inverse_temperature"]
    c = np.sqrt(2*e["ratio"])/gain
    coefficients = [c*np.asarray(s["fields"])-s["detune"] for s in e["settings"]]
    intervals = [s["band"] or (-np.inf, np.inf) for s in e["settings"]]
    all_weights = [cone(F, L, k, h, -np.inf, np.inf) for k, h in coefficients]
    requested = [cone(F, L, k, h, lo, hi) for (k, h), (lo, hi) in zip(coefficients, intervals)]
    separate = np.prod(all_weights)
    diffuse = np.prod([probability_mass(L, h, 0., np.inf) for _, h in coefficients])
    family_band = np.prod([probability_mass(L, h, max(0., lo), hi)
                           for (_, h), (lo, hi) in zip(coefficients, intervals)]) / diffuse
    root_scale = np.exp(e["biases"][0]/2)*np.sqrt(diffuse)/(c*np.sqrt(2*F))
    bridge_var = F*L/(F+L)
    tilt = np.mean([k-h for k, h in coefficients])
    site_prefactor = np.exp(e["biases"][1]/2)/(c*np.sqrt(2*(F+L)))
    site_scale = site_prefactor*probability_mass(bridge_var, tilt, 0., np.inf)
    band_lo = max(0., *[-hi for _, hi in intervals])
    band_hi = min(-lo for lo, _ in intervals)
    site_band = site_prefactor*probability_mass(bridge_var, tilt, band_lo, band_hi)/site_scale
    scale = root_scale + site_scale
    if not resolve:
        root_scale = site_scale = scale/2
    t = scale/(2*np.sqrt(separate))
    combined = t*np.sqrt(np.pi)*erfcx(t)
    fractions = {
        "separate": (1-combined)*np.prod(requested)/separate,
        "siblings": combined*root_scale/scale*family_band,
        "same": combined*site_scale/scale*site_band,
    }
    if e["relation"] == "any":
        return float(sum(fractions.values()))
    return float(fractions[e["relation"]])


def _response(experiments, gain):
    return np.array([_one(e, gain, resolve=False) for e in experiments], dtype=float)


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
