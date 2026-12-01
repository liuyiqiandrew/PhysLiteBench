from itertools import combinations, product

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import qmc

PARAMETER = "gain"
TRUE_PARAMETER = .998
CALIBRATION_SEED = 28315949
NOISE_FRACTION = .0037
TAG_NAMES = ("neither", "left", "right", "both")
POINTS = qmc.Sobol(d=3, scramble=True, seed=186213).random_base2(16)


def projected_cuts(available, groups, fixed, synchronized, unit):
    output = []
    for size in range(1, 1+len(available)):
        for subset in combinations(available, size):
            powers = .5 * sum(synchronized[i] for i in subset)
            for group in groups:
                items = sum(group.count(i) for i in subset)
                pinned = any(i in fixed for i in group)
                powers += max(0, items - (0 if pinned else 1))
            output.append((subset, unit*powers))
    return output


def restricted_gaussian(available, cuts, center, sigma, band, points):
    floors = {idx[0]: bound for idx, bound in cuts if len(idx) == 1}
    ceilings = dict.fromkeys(available, np.inf)
    if band is not None:
        floors[1] = max(floors[1], band[0])
        ceilings[1] = band[1]
        if floors[1] >= ceilings[1]:
            return 0.
    final = available[-1]
    weight = 1.
    drawn = {}
    for j, i in enumerate(available[:-1]):
        a = ndtr((floors[i]-center[i])/sigma[i])
        b = ndtr((ceilings[i]-center[i])/sigma[i])
        drawn[i] = center[i] + sigma[i]*ndtri(a+(b-a)*points[:, j])
        weight *= b-a
    minimum = np.full(len(points), floors[final])
    permitted = np.ones(len(points), dtype=bool)
    for idx, bound in cuts:
        subtotal = sum(drawn[i] for i in idx if i != final)
        if final in idx:
            minimum = np.maximum(minimum, bound-subtotal)
        else:
            permitted &= subtotal >= bound
    probability = ndtr((ceilings[final]-center[final])/sigma[final]) - ndtr((minimum-center[final])/sigma[final])
    return weight*np.mean(permitted*np.maximum(probability, 0.))


def integrate_configurations(e, setting, c, sigma, points):
    result = np.zeros((4, 2))
    read = setting["read"]
    tilt = c*np.asarray(setting["fields"]) - setting["detune"]
    center = sigma**2*tilt
    unit = e["color_cost"]/c
    for i, (tag_left, tag_right) in enumerate(((0,0), (1,0), (0,1), (1,1))):
        fixed = [j for j, b in ((0,tag_left), (3,tag_right)) if b]
        available = [j for j in range(4) if j not in fixed]
        gross = np.exp(.5*np.sum((sigma[available]*tilt[available])**2))
        for one, two in product((0,1), repeat=2):
            count = one+two
            synced = (0, one, two, 0)
            groups = [[0,1,2], [1,2,3]] if count == 0 else [[0,1,2,3]+[j for j in (1,2) if not synced[j]]]
            if count and len(fixed) == 2 and e["pulse"] == "raw":
                continue
            rank = sum(len(group)-1 for group in groups)
            if count > 0 and len(fixed) == 2:
                rank -= 1
            mark_penalty = .5*count if len(fixed) == 2 and e["pulse"] == "align" else 0.
            if rank + .5*count + mark_penalty != 4:
                continue
            cuts = projected_cuts(available, groups, fixed, synced, unit)
            prefactor = gross*e["amplitudes"][0]**one*e["amplitudes"][1]**two
            if mark_penalty:
                prefactor *= np.exp(-mark_penalty*unit*setting["detune"] - c*setting["offset"]*count)
            base = prefactor*restricted_gaussian(available, cuts, center, sigma, None, points)
            result[i,0] += base
            if read["tags"] in ("any", TAG_NAMES[i]) and read["sync"] in (-1,count):
                result[i,1] += (base if read["band"] is None else
                    prefactor*restricted_gaussian(available, cuts, center, sigma, read["band"], points))
    return result


def measure(e, gain, points=POINTS):
    if e["observable"] == "warm_energy":
        return -e["inverse_temperature"]*gain**2*e["variance"]
    c = np.sqrt(2*e["ratio"])/gain
    sigma = gain*np.sqrt(e["variances"])
    nodes, weights = roots_legendre(21)
    grids, measures = [], []
    for i, (lo, hi) in zip((0,3), e["windows"]):
        t = .5*((hi-lo)*nodes+hi+lo)
        grids.append(np.exp(-c*t))
        measures.append(.5*(hi-lo)*weights*np.exp(c*t)/(sigma[i]*np.sqrt(2*np.pi)))
    u,v = grids[0][:,None], grids[1][None,:]
    prob = np.ones((21,21))
    for setting in e["settings"]:
        all_mass, accepted = integrate_configurations(e, setting, c, sigma, points).T
        blend = lambda w: w[0]+w[1]*u+w[2]*v+w[3]*u*v
        prob *= blend(accepted) / blend(all_mass)
    return float(measures[0] @ prob @ measures[1])


def predict(inputs, gain):
    return np.array([measure(e, gain) for e in inputs])


def calibration_inputs():
    return [dict(observable="warm_energy", variance=float(v), inverse_temperature=float(b))
            for v in np.linspace(.568,1.302,12) for b in np.linspace(.088,.337,8)]


def tap(tags="both", sync=1, band=None, **kw):
    return dict(dict(fields=[.34, -.12, .28, -.37], detune=.42, offset=-.21,
                     read=dict(tags=tags,sync=sync,band=band)), **kw)


def sample(**kw):
    return dict(dict(observable="sector_record", variances=[.84, 1.01, .83, 1.13], ratio=.61,
                     color_cost=.86, amplitudes=[.69,.81], windows=[[-.91,.67],[-.83,.36]], pulse="align",
                     settings=[tap(), tap("any",-1, [.34,1.42], detune=-.53, offset=.18)]), **kw)


def hidden_inputs():
    locked = [sample(color_cost=k,settings=[tap("both",1,band),tap("both",1,detune=-.34,offset=-.52)])
              for k in (.43,.77,1.03) for band in (None,[.59,1.33],[.13,.79])]
    raw = [sample(color_cost=k, pulse=pulse, settings=[tap("any",2),tap("any",-1,band)])
           for k in (.33,.68,1.04) for pulse in ("raw","align") for band in (None,[.21,1.24])]
    covary = []
    for i,j,a in product(("left","right","neither"), (0,2), (.48,.91)):
        covary.append(sample(amplitudes=[a,.84],settings=[tap(i,j),tap("both",1, [0.,1.34],offset=-.41)]))
    return dict(aligned_single_synchronization=locked, raw_and_aligned_color_recursion=raw,
                repeated_mark_and_phase_reads=covary, warm_single_catalogue=calibration_inputs()[::15])


def brute_colors(mod, pattern, pins):
    counts = np.zeros(2, dtype=int)
    variable = 4-sum(pattern)+sum(x is None for x in pins)
    for values in product(range(mod), repeat=variable):
        q = iter(values)
        a0 = next(q) if pins[0] is None else pins[0]
        b3 = next(q) if pins[1] is None else pins[1]
        a1 = next(q)
        b1 = a1 if pattern[0] else next(q)
        a2 = next(q)
        b2 = a2 if pattern[1] else next(q)
        counts += [int(a0==a1==a2 and b1==b2==b3),1]
    return counts[0]/counts[1]


def checks():
    m = 5
    patterns = [(0,0),(1,0),(1,1)]
    unpinned = [brute_colors(m,p,(None,None)) for p in patterns]
    aligned = [brute_colors(m,p,(1,1)) for p in patterns]
    misaligned = [brute_colors(m,p,(1,2)) for p in patterns]
    assert np.allclose(unpinned, [m**-4,m**-4,m**-3])
    assert np.allclose(aligned, [m**-4,m**-3,m**-2])
    assert np.allclose(misaligned, [m**-4,0.,0.])
    second_mesh = qmc.Sobol(d=3,scramble=True,seed=153591).random_base2(18)
    sample_settings = [sample(), sample(pulse="raw", settings=[tap("any",2),tap("left",0)])]
    original = [measure(e,TRUE_PARAMETER) for e in sample_settings]
    larger = [measure(e,TRUE_PARAMETER,second_mesh) for e in sample_settings]
    assert np.max(np.abs(np.asarray(original)-larger)) < 5e-5, (original,larger)
    return dict(exact_color_population=m, unpinned_sector_probabilities=unpinned,
                aligned_sector_probabilities=aligned, misaligned_sector_probabilities=misaligned,
                original_integrated_predictions=original, denser_independent_predictions=larger)
