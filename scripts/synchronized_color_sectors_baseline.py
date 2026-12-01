from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, roots_legendre

BOUNDS = (.69, 1.31)
_nodes, _weights = roots_legendre(18)
_nodes, _weights = (_nodes + 1) / 2, _weights / 2
NAMES = ("neither", "left", "right", "both")


def integrate_debts(parts, budget):
    if not parts:
        return 1.

    def integrate(i, left):
        lo, hi, mean, sigma = parts[i]
        top = np.maximum(lo, np.minimum(hi, left - sum(p[0] for p in parts[i+1:])))
        if i == len(parts) - 1:
            return ndtr((top-mean)/sigma) - ndtr((lo-mean)/sigma)
        rest = parts[i+1:]
        changes = sorted(set(round(sum(values), 14)
                             for values in product(*[p[:2] for p in rest])), reverse=True)
        breaks = [np.zeros_like(left) + lo]
        breaks.extend(np.maximum(lo, np.minimum(top, left-k)) for k in changes)
        breaks.append(top)
        value = np.zeros_like(left)
        for lower, upper in zip(breaks, breaks[1:]):
            widths = upper-lower
            if not np.any(widths > 1e-14):
                continue
            points = lower[..., None] + widths[..., None]*_nodes
            density = np.exp(-.5*((points-mean)/sigma)**2) / (sigma*np.sqrt(2*np.pi))
            child = integrate(i+1, left[..., None]-points)
            value += widths * ((density*child) @ _weights)
        return value

    return integrate(0, np.array(float(budget)))


def gaussian_piece(means, sigmas, free, shifts, caps, total, band=None):
    positive = []
    negative = []
    for i in free:
        mean, sigma, shift = means[i], sigmas[i], shifts[i]
        lower, upper = band if i == 1 and band is not None else (-np.inf, np.inf)
        pos = ndtr((mean-max(shift, lower))/sigma) - ndtr((mean-upper)/sigma)
        positive.append(max(0., pos))
        start, stop = max(0., shift-upper), min(caps[i], shift-lower)
        negative.append((start, stop, shift-mean, sigma))
    prob = 0.
    for mask in product((False, True), repeat=len(free)):
        parts = [p for choose, p in zip(mask, negative) if choose]
        if any(lo >= hi for lo, hi, _, _ in parts) or sum(p[0] for p in parts) > total:
            continue
        weight = np.prod([w for choose, w in zip(mask, positive) if not choose])
        if weight:
            prob += weight*integrate_debts(parts, total)
    return prob


def sector_mass(sigmas, e, stage, pins, pattern, c, tracked, band=None):
    groups = ({0}, {0, 1}, {0, 1}, {1})
    free_groups = {0, 1} - ({0} if pins & 1 else set()) - ({1} if pins & 2 else set())
    locks = np.array([0, *pattern, 0])
    count = int(locks.sum())
    keys = np.array([1, 2, 2, 1]) - locks
    if count:
        groups = ({0},)*4
        free_groups = set() if pins else {0}
        if not tracked:
            keys = np.ones(4)
    unit = e["color_cost"]/c
    caps = [unit*len(g & free_groups) for g in groups]
    shifts = unit*(keys+.5*locks)
    available = [i for i in range(4) if (i, pins) not in ((0, 1), (0, 3), (3, 2), (3, 3))]
    fields = c*np.array(stage["fields"]) - stage["detune"]
    means = sigmas**2*fields
    prob = gaussian_piece(means, sigmas, available, shifts, caps, unit*len(free_groups), band)
    mass = prob*np.exp(.5*np.sum((sigmas[available]*fields[available])**2))
    mass *= np.prod([a for a, locked in zip(e["amplitudes"], pattern) if locked])
    if pins == 3 and e["pulse"] == "align":
        mass *= np.exp(-count*(.5*unit*stage["detune"]+ c*stage["offset"]))
    return mass


def setting_masses(sigmas, e, stage, c, tracked):
    totals, matching = np.zeros(4), np.zeros(4)
    read = stage["read"]
    for pins in range(4):
        for pattern in product((0, 1), repeat=2):
            count = sum(pattern)
            aligned = pins == 3 and e["pulse"] == "align"
            if (count == 1 and not aligned) or (count and pins == 3 and not aligned):
                continue
            m = sector_mass(sigmas, e, stage, pins, pattern, c, tracked)
            totals[pins] += m
            if read["tags"] in ("any", NAMES[pins]) and read["sync"] in (-1, count):
                matching[pins] += (m if read["band"] is None else
                                   sector_mass(sigmas, e, stage, pins, pattern, c, tracked, read["band"]))
    return totals, matching


def _one(e, gain, tracked=True):
    if e["observable"] == "warm_energy":
        return -gain**2*e["variance"]*e["inverse_temperature"]
    c = np.sqrt(2*e["ratio"])/gain
    sigmas = gain*np.sqrt(np.asarray(e["variances"]))
    keys = []
    marking = 1.
    for j, (lower, upper) in zip((0, 3), e["windows"]):
        lo, hi = np.exp(c*np.array([lower, upper]))
        marking *= (hi-lo)/(c*sigmas[j]*np.sqrt(2*np.pi))
        keys.append(1/(lo+(hi-lo)*_nodes))
    left, right = keys[0][:, None], keys[1][None, :]
    mark_weights = np.array(np.broadcast_arrays(1., left, right, left*right))
    survival = np.ones((len(left), right.size))
    for stage in e["settings"]:
        overall, matching = setting_masses(sigmas, e, stage, c, tracked)
        survival *= np.einsum("i,ijk->jk", matching, mark_weights) / np.einsum("i,ijk->jk", overall, mark_weights)
    return marking*float(_weights @ survival @ _weights)


def _response(inputs, gain):
    return np.array([_one(e, gain, tracked=False) for e in inputs], dtype=float)


class Model:
    def fit(self, records):
        inputs = [row["input"] for row in records]
        values = np.array([row["value"] for row in records])
        sigma = np.array([row["sigma"] for row in records])

        def chi2(gain):
            residuals = (_response(inputs, gain) - values)/sigma
            return residuals @ residuals

        result = minimize_scalar(chi2, bounds=BOUNDS, method="bounded", options={"xatol": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        self.gain = float(result.x)
        return self

    def predict(self, experiments):
        return _response(experiments, self.gain)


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
