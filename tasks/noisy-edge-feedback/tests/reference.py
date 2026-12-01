import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

PARAMETER = "gain"
TRUE_PARAMETER = 1.074
CALIBRATION_SEED = 28314539
NOISE_FRACTION = .0037
X,W = leggauss(22)


def interval(a,b):
    return (a+b)/2+(b-a)*X/2,W*(b-a)/2


def gauss(x,v):
    return np.exp(-x*x/(2*v))/np.sqrt(2*np.pi*v)


def evaluate(e,g):
    V = g*g*np.asarray(e["variances"])
    if e["observable"]=="warm_energy":
        return -e["inverse_temperature"]*sum(V)
    c = np.sqrt(2*e["ratio"])/g
    jacobians, axes = [],[]
    count = 1.
    for j,J in enumerate(e["jitters"]):
        a,b = e["detector_bands"][j]
        u,v = e["residual_bands"][j]
        cost = gauss(c*J/2,V[j])
        count *= cost*(np.exp(c*b)-np.exp(c*a))/c*(ndtr(v/np.sqrt(J))-ndtr(u/np.sqrt(J)))
        q,wq = interval(np.exp(-c*b),np.exp(-c*a))
        p,wp = interval(u,v)
        axes.append((q,p))
        jacobians.append(cost*(wq/(c*q*q))[:,None]*(wp*gauss(p,J)))
    if e["observable"]=="registered_count":
        return float(count)
    product = 1.
    for s in e["settings"]:
        h = c*np.array(s["fields"])-s["window"]
        mr,ml = V*h
        sv = V[0]+V[1]
        root_cond = np.sqrt(V[0]*V[1]/sv)
        def mass(t):
            mean = mr+(t-mr-ml)*V[0]/sv
            return gauss(t-mr-ml,sv)*ndtr(mean/root_cond)
        bulk = np.exp(V@(h*h)/2)*quad(mass,0,28,epsabs=2e-12)[0]
        local = np.exp(ml*h[1]/2)*ndtr(ml/np.sqrt(V[1]))
        root,site = [(q[:,None]*np.exp(-c*k*p)).ravel()
                     for (q,p),k in zip(axes,s["feedback"])]
        numerator = root[:,None]*site
        product = product*numerator/(bulk+root[:,None]*local+numerator)
    return float(jacobians[0].ravel()@(product@jacobians[1].ravel()))


def predict(experiments,g):
    return np.array([evaluate(e,g) for e in experiments],dtype=float)


def calibration_inputs():
    return [dict(observable="warm_energy",variances=[.51+.059*(i%13),.53+.052*(i%14)],ratio=.52,
                 inverse_temperature=float(t)) for i,t in enumerate(np.linspace(.081,.339,105))]


def case(**updates):
    e = dict(observable="feedback_return",variances=[.57,.61],ratio=.71,jitters=[1.31,1.42],
             detector_bands=[[-.82,.94],[-1.03,.72]],residual_bands=[[-1.41,.65],[-.81,1.31]],
             settings=[dict(window=.33,fields=[-.52,.31],feedback=[.64,-.72]),
                       dict(window=-.25,fields=[.39,-.54],feedback=[-.67,.57])])
    return dict(e,**updates)


def registered(e):
    result = dict(e,observable="registered_count")
    result.pop("settings")
    return result


def hidden_inputs():
    groups = {"compensated_measurement":[registered(case()),registered(case(jitters=[.22,.35])),
                                        registered(case(residual_bands=[[-1.25,-.23],[.32,1.47]]))],
              "conditioned_feedback":[case(),case(settings=[dict(window=0.,fields=[0.,0.],feedback=[0.,0.])]*2)],
              "feedback_with_residual_cuts":[case(residual_bands=[[-1.48,-.23],[.22,1.41]]),
                                             case(residual_bands=[[.22,1.36],[-1.31,-.25]])],
              "warm_calibration":calibration_inputs()[::11]}
    rng = np.random.default_rng(591867)
    for j in range(8):
        kw = dict(variances=rng.uniform(.5,1.23,2).tolist(),ratio=float(rng.uniform(.33,.75)),
                  jitters=rng.uniform(.59,1.43,2).tolist(),
                  settings=[dict(window=float(rng.uniform(-1.,1.)),fields=rng.uniform(-1.,1.,2).tolist(),
                                 feedback=rng.uniform(-.86,.86,2).tolist()) for _ in range(2)])
        groups["compensated_measurement"].append(registered(case(**kw)))
        groups["conditioned_feedback"].append(case(**kw))
        groups["feedback_with_residual_cuts"].append(case(**kw,residual_bands=[[-1.46+.07*j,-.12+.12*j],[.25,1.46]]))
    return groups


def checks():
    e = case()
    v = e["variances"][0]*TRUE_PARAMETER**2
    c = np.sqrt(2*e["ratio"])/TRUE_PARAMETER
    m,J = .31,e["jitters"][0]
    N = 1e10
    mean = c*N*v+.5*c*J*np.sqrt(N)
    var = N*v+J*np.sqrt(N)
    exact = np.sqrt(N)*np.exp(.5*c*c*N*v-(m-mean)**2/(2*var))/np.sqrt(2*np.pi*var)
    limit = gauss(c*J/2,v)*np.exp(c*m)
    posterior_mean = (N*v/var)*(m+.5*c*J*np.sqrt(N))
    mean_error = (posterior_mean-.5*c*J*np.sqrt(N))/N**.25
    posterior_var = J*N*v/var
    assert abs(exact/limit-1)<.0001 and abs(mean_error)<.01 and abs(posterior_var/J-1)<.0001
    observed,feedback = predict([registered(e),e],TRUE_PARAMETER)
    assert 0.<feedback<observed
    return dict(finite_read_density=[exact,limit],scaled_posterior=[mean_error,posterior_var,J],
                joint_record_below_count=[feedback,observed])
