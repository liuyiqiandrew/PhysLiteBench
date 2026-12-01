from functools import lru_cache
import json

import numpy as np
from scipy.special import betainc, betaincinv, erfc, erfcinv
from scipy.stats import qmc

PARAMETER = "gain"
TRUE_PARAMETER = 1.084
CALIBRATION_SEED = 28315633
NOISE_FRACTION = .0037
P = qmc.Sobol(5, scramble=True, seed=746061).random_base2(17).T
G = erfcinv(P[:4])**2
LINKS = np.array([[1.,-1.,0.,0.],[0.,1.,0.,-1.],[1.,0.,-1.,0.],[0.,0.,1.,-1.],[0.,1.,-1.,0.]])
INTERNAL = LINKS[:,1:3]


def measured_power(e, totals, arm):
    selected = np.ones(totals.shape[1])
    for extras, middle in zip(e["series"], e["bridge"]):
        all_R = np.vstack([totals + np.array(extras)[:,None], np.full(totals.shape[1], middle)])
        conductance = 1/all_R.T
        M = (INTERNAL.T[None,:,:]*conductance[:,None,:]) @ INTERNAL
        A = (-(conductance*LINKS[:,0])@INTERNAL)[...,None]
        v = np.linalg.solve(M,A)[...,0]
        differences = (v @ INTERNAL.T+LINKS[:,0])[:,:4]
        currents = differences*conductance[:,:4]
        heat = (currents*currents)*totals.T
        selected *= heat[:,arm]/heat.sum(axis=1)
    return selected


@lru_cache(maxsize=300)
def averaged(raw, gain):
    e = json.loads(raw)
    k = np.pi*gain*np.array(e["scales"])/4
    base = k[:,None]/G
    target = range(4) if e["arm"] < 0 else (e["arm"],)
    bound = e["total_band"]
    fraction = e["fraction_band"] or (0.,1.)
    answer = 0.
    for arm in target:
        values = base.copy()
        if e["relation"] == "arm":
            mass = 1.
            if bound is not None:
                ca, cb = erfc(np.sqrt(k[arm]/np.array(bound)))
                mass = cb-ca
                values[arm] = k[arm]/erfcinv(ca+mass*P[arm])**2
        else:
            residual = k[arm]/(-np.log(P[arm]))
            if bound is not None:
                L, H = bound
                lo = np.maximum(fraction[0],1-residual/L)
                hi = np.maximum(0.,np.minimum(fraction[1],1-residual/H))
            else:
                lo,hi = fraction
            u,v = betainc(1.5,.5,lo), betainc(1.5,.5,hi)
            volume = np.maximum(0.,v-u)
            selection = betaincinv(1.5,.5,np.minimum(u+volume*P[4],np.nextafter(1.,0.)))
            values[arm] = residual/(1-selection)
            mass = volume/2
        answer += np.mean(mass*measured_power(e,values,arm))
    return float(answer)


def evaluate(e, gain):
    if e["observable"] == "reference_resistance":
        return e["setting"]*gain
    return averaged(json.dumps(e, sort_keys=True), gain)


def predict(inputs, gain):
    return np.array([evaluate(e,gain) for e in inputs], dtype=float)


def calibration_inputs():
    return [dict(observable="reference_resistance",setting=float(x)) for x in np.linspace(.272,1.677,103)]


def case(rel="resistor", a=-1, total=None, fraction=None, **kw):
    e = dict(observable="heat_record", scales=[.49,1.04,.78,1.27], relation=rel, arm=a,
             series=[[.05,.19,1.74,.21],[1.76,.48,.09,1.47]], bridge=[.23,2.89],
             total_band=total, fraction_band=fraction)
    return dict(e,**kw)


def hidden_inputs():
    A = [case("arm"),case("arm",a=1,total=[.26,2.1]),case("arm",a=0,total=[1.1,4.17]),
         case(a=0),case(a=3),case(),case(total=[.42,1.81]),case(total=[4.27,21.8]),
         case(a=2,total=[.95,2.77],fraction=[.2,.63]),case(a=3,total=[5.5,25.],fraction=[.58,1.]),
         case(total=[.3,3.07],fraction=[.74,1.]),case(total=[4.83,39.],fraction=[.03,.42])]
    B = [case(a=0,total=[.2,1.44],fraction=[.0,.37]),case(a=0,total=[.2,1.44],fraction=[.59,1.]),
         case(a=1,total=[11.2,43.2],fraction=[.0,.5]),case(a=1,total=[11.2,43.2],fraction=[.8,1.]),
         case(total=[1.,4.1],fraction=[.22,.63]),case(total=[1.,4.1],fraction=[.77,1.])]
    rng = np.random.default_rng(451987)
    for i in range(9):
        config = dict(scales=rng.uniform(.372,1.456,4).tolist(),
                      series=rng.uniform(.032,1.837,(2,4)).tolist(),bridge=rng.uniform(.173,3.093,2).tolist())
        low = float(rng.uniform(.23,4.35))
        high = low+float(rng.uniform(.96,10.4))
        band = [float(rng.uniform(0,.31)),float(rng.uniform(.65,1))]
        A.append(case(rel="arm" if i%3==2 else "resistor",a=i%4,total=[low,high],**config))
        B.append(case(a=i%4 if i%3 else -1,total=[low,high],fraction=band,**config))
    return dict(arm_and_total_selection=A, individual_fraction_selection=B,
                resistance_checks=calibration_inputs()[::14])


def checks():
    rng = np.random.default_rng(348739)
    gain = TRUE_PARAMETER
    e = case(a=1, total=[.34,4.71], fraction=[.11,.81])
    target = evaluate(e,gain)
    simulations = []
    for n in [32,128,512]:
        result = []
        scales = gain*np.asarray(e["scales"])[:,None,None]/n**2
        for _ in range(10):
            point = scales/rng.random((4,2400,n))**2
            totals = point.sum(axis=2)
            f = point[1]/totals[1,:,None]
            active = (e["fraction_band"][0] <= f)&(f <= e["fraction_band"][1])
            low,high = e["total_band"]
            eligible = (low <= totals[1])&(totals[1] <= high)
            x = measured_power(e,totals,1)*eligible*np.sum(active*f*f,axis=1)
            result.append(x.mean())
        simulations.append(float(np.mean(result)))
    assert abs(simulations[-1]-target)<.0017, (simulations,target)
    assert evaluate(case("arm"),gain)>evaluate(case(),gain)>0
    return dict(original_sizes=[32,128,512], observations_per_size=24000,
                direct_repeat_probabilities=simulations, stable_limit=float(target))
