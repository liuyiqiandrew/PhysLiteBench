# Entropy surplus reservoir return

A size-N random tree has floor(exp(N ratio*v_F)) families with independent centered Gaussian energies X of variance N gain² v_F. Each contains two banks b=0,1 with floor(exp(N*(ratio*v_b+s_b))) sites. Their centered Gaussian increments Y are independent and have variance N gain² v_b. Set s_0=0 and s_1 equal to `surplus`. Every family shares its own X. All energies are frozen across settings. Put a=gain*sqrt(2 ratio), c=sqrt(2 ratio)/gain, x=(X+Na v_F)/sqrt(N), and y=(Y+Na v_b)/sqrt(N).

In each setting use inverse temperature β=c+window/sqrt(N). A site in bank b has energy

    X+Y+Na(v_F+v_b)+N*s_b/β+offsets[b]−fields[0]*x−fields[1]*y.

Each of the two `settings` supplies its own `window`, `offsets` and `fields`, with the latter two arrays of length two. There is one Gibbs normalization across both banks. The apparatus uses the actual gain in the temperature and compensation.

Find exactly one family with sqrt(N)*x in `root_window`, and within it exactly one bank-0 site with sqrt(N)*y in `line_window`. Other counts fail the shot. For `reservoir_return` make one independent Gibbs draw per setting and require the selected site both times. If `extra` is an object, make one more independent draw in its `setting` (0 or 1), requiring its `bank` (0 or 1) and y in its `band`. Its `region` is either `local`, the selected family but a different site, or `remote`, a different family. Null extra omits that draw.

Return the limit of N times the probability of the full record over original samples. Apply all filters and normalize at finite N. Inputs are the named keys, `observable`, and `variances`=[v_F,v_0,v_1]. Variances are in [.5,1.24], ratio in [.33,.74], surplus in [0,.65], and offsets, fields and windows in [−1.05,1.05]. The interval endpoints are increasing in [−1.54,1.54].

For `warm_energy` use only observable, variances, ratio and inverse_temperature in [.08,.34]. Keep bank 0 with energy X+Y and return its limiting mean per N. Fit gain in [.69,1.31]. Calibration rows have input, value and positive sigma. Implement `Model.fit(records)` storing `self.gain` and returning self, and `Model.predict(experiments)` returning one-dimensional NumPy predictions in input order including empty input.
