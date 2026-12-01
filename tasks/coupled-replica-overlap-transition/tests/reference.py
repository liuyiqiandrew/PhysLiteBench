from functools import lru_cache
import json

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER = "gain"
TRUE_PARAMETER = 1.078
CALIBRATION_SEED = 28315611
NOISE_FRACTION = .0037


def gauss(v, x):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def half_integral(v, h, interval):
    lo, hi = interval
    return quad(lambda x: np.exp(h*x-x*x/(2*v))/np.sqrt(2*np.pi*v),
                lo, hi, epsabs=1e-11)[0] if hi > lo else 0.


def region(F, L, a, b, lower, upper):
    width = np.sqrt(L)
    center = L*b
    def marginal(x):
        low = max(lower, -x)
        if low >= upper:
            return 0.
        inside = ndtr((center-low)/width)-ndtr((center-upper)/width)
        return np.exp(a*x-x*x/(2*F)+L*b*b/2)*inside/np.sqrt(2*np.pi*F)
    edges = [0.] + sorted(-u for u in (lower, upper) if -np.inf < u < 0.) + [np.inf]
    return sum(quad(marginal, x, y, epsabs=1e-11)[0] for x, y in zip(edges[:-1],edges[1:]))


@lru_cache(maxsize=400)
def statistics(raw, gain):
    e = json.loads(raw)
    F, L = np.asarray(e["variances"])*gain*gain
    c = np.sqrt(2*e["ratio"])/gain
    bands = [s["band"] or [-np.inf, np.inf] for s in e["settings"]]
    fields = [[c*a-s["detune"] for a in s["fields"]] for s in e["settings"]]
    D, D_selected, C, C_selected = 1., 1., 1., 1.
    for (a, b), (low, high) in zip(fields, bands):
        D *= region(F, L, a, b, -np.inf, np.inf)
        D_selected *= region(F, L, a, b, low, high)
        C *= half_integral(L, b, (0., np.inf))
        C_selected *= half_integral(L, b, (max(0.,low), high))
    k_f = np.sqrt(np.pi*C*np.exp(e["biases"][0]))*gauss(F, 0.)/c
    h = sum(a-b for a,b in fields)/2
    def atom_density(x):
        return np.exp(h*x-x*x/(2*F)-x*x/(2*L))/(2*np.pi*np.sqrt(F*L))
    prefactor = np.sqrt(np.pi*np.exp(e["biases"][1]))/c
    k_s = prefactor*quad(atom_density, 0., np.inf, epsabs=1e-11)[0]
    low = max(0., -bands[0][1], -bands[1][1])
    high = min(-bands[0][0], -bands[1][0])
    k_selected = prefactor*quad(atom_density, low, high, epsabs=1e-11)[0] if high > low else 0.
    return D, D_selected, k_f, k_f*C_selected/C, k_s, k_selected


def evaluate(e, gain):
    if e["observable"] == "warm_calorimeter":
        return -sum(e["variances"])*gain*gain*e["inverse_temperature"]
    D, Dg, f, fg, s, sg = statistics(json.dumps(e, sort_keys=True), gain)
    unit = f+s+np.sqrt(D)
    def relax(x):
        return np.exp(-(D/unit**2)*x*x-((f+s)/unit)*x)
    plain = quad(lambda x: 2*x*Dg/unit**2*relax(x), 0., np.inf, epsabs=1e-11)[0]
    accepted = quad(relax, 0., np.inf, epsabs=1e-11)[0]/unit
    components = dict(separate=plain, siblings=fg*accepted, same=sg*accepted)
    return float(sum(components.values()) if e["relation"] == "any" else components[e["relation"]])


def predict(inputs, gain):
    return np.array([evaluate(e, gain) for e in inputs], dtype=float)


def calibration_inputs():
    rng = np.random.default_rng(737246)
    return [dict(observable="warm_calorimeter", variances=rng.uniform(.54,1.28,2).tolist(),
                 ratio=float(rng.uniform(.32,.76)), inverse_temperature=float(t))
            for t in np.linspace(.103,.338,105)]


def setting(a, b, t, band):
    return dict(fields=[a,b], detune=t, band=band)


def case(relation="any", band0=None, band1=None, **kw):
    e = dict(observable="overlap_record", variances=[.74,.91], ratio=.48,
             biases=[1.02,-.91], relation=relation,
             settings=[setting(.62,-.44,.25,band0),setting(-.51,.89,-.37,band1)])
    return dict(e, **kw)


def hidden_inputs():
    relations = ["separate", "siblings", "same"]
    A = [case(r) for r in relations] + [case(r, biases=[-.95,1.09]) for r in relations]
    A.extend([case(r, biases=[.0,.0], settings=[setting(0.,0.,0.,None)]*2) for r in relations])
    B = [case("any",[0.,1.42],[-1.33,0.]), case("siblings",[0.,.91],[.26,1.33]),
         case("siblings",[-1.38,-.02],None), case("same",[-1.32,-.08],[-.97,-.44]),
         case("same",[-.94,-.33],[.05,1.1]), case("separate",[-1.56,-.63],[-1.22,-.71]),
         case("any",[-1.33,.43],[-.91,.32]), case("any",[.1,1.4],[.22,1.5]),
         case("any",[-1.53,-.11],[-1.25,-.21]), case("same",[-1.52,-.51],[-.51,-.13])]
    rng = np.random.default_rng(159754)
    for i in range(8):
        config = dict(variances=rng.uniform(.537,1.28,2).tolist(), ratio=float(rng.uniform(.33,.753)),
                      biases=rng.uniform(-1.15,1.15,2).tolist())
        fa = rng.uniform(-1.15,1.15,(2,3))
        bands=[[-1.49+.08*i,.84+.05*i],[-1.23+.055*i,1.33-.082*i]]
        A.append(case(relations[i%3],settings=[setting(*v,None) for v in fa],**config))
        B.append(case((["any"]+relations)[i%4],settings=[setting(*v,w) for v,w in zip(fa,bands)],**config))
    return dict(overlap_phase_weights=A, band_resolved_population=B,
                warm_checks=calibration_inputs()[::14])


def checks():
    g = TRUE_PARAMETER
    e = case()
    D, _, f, _, s, _ = statistics(json.dumps(e, sort_keys=True),g)
    rng = np.random.default_rng(762303)
    F, S = np.array([f,s])[:,None]**2/(2*rng.normal(size=(2,1000000))**2)
    measured = np.array([(D/(D+F+S)).mean(),(F/(D+F+S)).mean(),(S/(D+F+S)).mean()])
    references = predict([case(r) for r in ("separate","siblings","same")],g)
    assert np.max(np.abs(measured-references)) < .0014
    assert abs(references.sum()-1.) < 1e-12
    assert abs(evaluate(case("any"),g)-1.) < 1e-12
    assert evaluate(case("same",[-.2,.1],[.0,.32]),g) == 0
    assert evaluate(case("siblings",[-.3,.0],None),g) == 0
    return dict(relation_samples=measured.tolist(), limiting_probabilities=references.tolist(),
                independent_stable_samples=len(F), signed_bands=True, separate_mass=float(D),
                sibling_scale=float(f), same_site_scale=float(s))
