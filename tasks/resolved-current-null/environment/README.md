# Resolved current-null bands

A series bank contains N actual resistors. Their resistances are independent and equal in law to (gain*scale/N)² Y, with P(Y>y)=y^(−1/2) for y≥1. Let S be the sum of the original resistances. The same bank is used in every measurement of one shot.

For the lock instrument attach a fixed series resistance `detector_load` and apply unit voltage to the series circuit. Let V=S/(S+detector_load) be the bank voltage and I=1/(S+detector_load) the current. The reference voltage is V₀=reference/(reference+detector_load), using the input `reference`. The shot locks if |V−V₀|**p * I**q < ε, where [p,q] is the integer input `powers`.

Then use each of the two `settings` in turn on the original bank. In a setting add its own fixed series resistance `standard`, drive the series circuit with unit voltage and draw one actual element with probability proportional to its Joule power. The setting's `read` is `"random"` to require one of the original resistors, `"standard"` to require its fixed element, or `"any"`. The two draws are independent given the original bank. Neither fixed standard belongs to the random bank.

The `relation` can be `"same_random"` for the same original resistor, `"different_random"` for two distinct original resistors, or `"any"`. A nonnull `total_band` requires S in that interval. A nonnull `fraction_band` is allowed only for same_random and requires the selected resistor's original resistance divided by S in that interval. All bands include their endpoints. The record succeeds when both reads, the relation and the applicable bands hold.

For `observable="null_record"` always take N→∞ first at fixed ε, then ε↓0. With `normalization="conditional"` return the limiting probability of the successful record given only the lock. With `"coefficient"` divide the joint success and lock probability by ε**min(1/p,1/(2*q)) before taking the small-tolerance limit.

The null_record keys are `observable`, `scale`, `detector_load`, `reference`, `powers`, `settings`, `relation`, `total_band`, `fraction_band`, and `normalization`. Scale is in [.47,1.39], detector_load in [.32,1.43], reference in [.35,8.2], p in {1,2,3,4}, q in {1,2}, and both standards in [.22,1.49]. Total band endpoints lie in [.22,24.8] with width at least .28. Fraction band endpoints lie in [0,1] with width at least .14. Upper endpoints may equal one or lie arbitrarily close to it.

For `observable="reference_drop"` use only `drive` in [.26,1.68]. Return the drop gain*drive at unit current across an independent resistor of resistance gain*drive. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` gives a one-dimensional NumPy array in input order including empty input.
