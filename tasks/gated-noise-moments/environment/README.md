# Gated noise moments

Each of two banks contains N actual emitters. A bank-j emitter has strength J=(gain*scales[j]/N)² Y with independent Y and P(Y>y)=y^(−1/2) for y≥1. The total original strength of bank j is Sⱼ. An exposure gives every emitter an independent real centered Gaussian amplitude A with variance J, conditional on the frozen strengths. Let Z₀,Z₁ be the two sums of amplitudes in this same exposure.

Keep the exposure if both

```
abs(Z_0 + Z_1) < epsilon
abs(Z_0 + Z_1 + coupling*epsilon**rate*Z_1) < width*epsilon
```

hold. In each of the two `settings` draw one actual emitter with weight equal to its original J times the corresponding entry in the setting's two `multipliers`. Draw independently given the frozen strengths, using weights independent of the exposure amplitudes. The setting's `read` is 0 or 1 to require that bank, or −1 for either.

The `relation` is `"same"` for the same actual emitter, `"different"` for distinct actual emitters, or `"any"`. The two entries of `total_bands` are null or require that bank's S in the inclusive interval. An exposure that misses either read, either band or the relation has score zero. Otherwise the score is the product of A²/J from the two drawn emitters, using the very same exposure that passed the two gates. If the emitter is drawn twice, use its one amplitude for both factors.

For `observable="noise_record"`, take N→∞ at fixed ε, then ε↓0. With `normalization="conditional"` return the limiting mean score given only the two exposure gates. With `"coefficient"` take the joint expected score times both gate indicators, divided by ε**(2−rate) if rate<1, or by ε otherwise, before the ε limit.

The noise_record keys are `observable`, `scales`, `coupling`, `width`, `rate`, `settings`, `total_bands`, `relation`, and `normalization`. Scales lie in [.49,1.42], coupling in [.4,1.45], width in [.53,1.52], rate in [.43,1.55], multipliers in [.32,1.56], and band endpoints in [.24,23.5] with width at least .29.

For `observable="reference_noise"` use only `drive` in [.27,1.72]. Return the standard deviation gain*drive of a separate Gaussian amplitude source. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value`, and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` gives a one-dimensional NumPy array in input order including empty input.
