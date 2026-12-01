# Twin-Fock parity echo

In each of two independent preparations, input ports a and b contain exactly N identical bosons each, in the Fock state |N,N>. Each preparation passes through a lossless beam splitter. At angle θ its creation-operator transformation is a†→cos(θ)*a†+sin(θ)*b† and b†→−sin(θ)*a†+cos(θ)*b†.

For setting j use angle

```
theta_j = pi/4 + (imbalance_ticks[j]/10)*N**(-zeta)
zeta = .52 + .31*gain*resolution
```

Record Kⱼ, the integer output occupation in port a. The lock requires K₁−K₀ to equal the integer `count_shift`, exactly. Apply the following record filters after the lock:

- `parity` equal to 0 or 1 requires that parity of K₀. A value −1 allows either.
- `edge` is `"low"` to require K₀<N, `"high"` to require K₀>N, or `"any"`.
- A nonnull `log_band` requires log(1+min(K₀,2*N−K₀))/log(N) within the supplied inclusive interval.

For `observable="parity_record"` and `normalization="conditional"` return the limiting N→∞ probability that the record filters hold given only the lock. With `"coefficient"` multiply the probability of the lock and record by N/log(N) before the N limit. Form each independent Born distribution and the count tests at finite N. Use natural logarithms.

The parity_record keys are `observable`, `resolution`, `imbalance_ticks`, `count_shift`, `parity`, `edge`, `log_band`, and `normalization`. Resolution is in [.13,1.08], imbalance ticks are integers in [−18,18], and count_shift an integer in [−3,3]. For an odd shift at least one imbalance tick is nonzero. Nonnull log band endpoints lie in [0,1] with width at least .18.

For `observable="reference_transmission"` use only `drive` in [.16,1.04]. A separate beam splitter at angle gain*drive receives one boson in input port b. Return its probability of exiting port a. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value`, and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` gives a one-dimensional NumPy array in input order including empty input.
