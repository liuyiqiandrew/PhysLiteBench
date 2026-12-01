# Saturated signal matching

Two parallel conductance banks each hold N actual elements. An element in bank j has conductance (gain*scales[j]/N)² Y, with independent Y and P(Y>y)=y^(−1/2) for y≥1. Write Sⱼ for the original bank totals.

A detector reads one signal from each bank. For bank j its signal as a function of total S is

```
heights[j] * (p**p / (p-1)**(p-1)) * loads[j]**(p-1) * S/(S+loads[j])**p
```

where integer p is given by `power`. Keep the shot when the absolute signal difference is less than ε. Heights are the two peak values of the response.

In each of the two `settings` drive each bank with a terminal voltage whose square is given by that setting's two `drives`. Draw one actual element from across both banks with probability proportional to its own Joule power. Each setting's `read` is 0 or 1 to require its bank number, or −1 for either. The draws are independent given the original sample.

If an entry in `total_bands` is nonnull, require the original total of that bank in its supplied inclusive interval. The `relation` is `"same"` for the same actual element, `"different"` for distinct elements, or `"any"`. Record success requires both reads, any total bands, and the relation.

For `observable="signal_record"` take N→∞ at fixed ε, then ε↓0. With `normalization="conditional"` return the limiting record probability given only the signal match. With `"coefficient"` divide the joint record and match probability by ε*log(1/ε) for p=2 or by sqrt(ε) for p=3 before taking the ε limit.

The signal_record keys are `observable`, `scales`, `heights`, `loads`, `power`, `settings`, `total_bands`, `relation`, and `normalization`. Scales are in [.48,1.39], heights in [.46,1.42], loads in [.38,2.16], drives in [.33,1.51], and power is 2 or 3. Nonnull total band endpoints are in [.21,21.8] with width at least .28.

For `observable="reference_conductance"` use only `drive` in [.26,1.72]. Return the conductance gain*drive of a separate reference element. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value`, and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` gives a one-dimensional NumPy array in input order including empty input.
