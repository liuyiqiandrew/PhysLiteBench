# Product load logarithmic division

Two independent banks each have N actual positive-response elements. In bank i an element's original response is W=gain*scales[i]*V/N², where V≥1 and Pr(V>v)=v^(−1/2) for v≥1. Let Tᵢ be the total original response of bank i. The sample stays fixed.

The alarm has factors Yᵢ=(Tᵢ+backgrounds[i])^gate_powers[i]. With a large threshold R require Y₀Y₁>R. `log_band` is null or an interval for log(Y₀)/log(Y₀Y₁). `overrun_band` is null or an interval for Y₀Y₁/R. The logarithms are natural. A nonnull `load_band` requires the original T of `load_bank` in its interval, with load_bank 0 or 1. Use load_bank −1 if load_band is null. All intervals are inclusive.

Each of the two entries of `settings` has two `multipliers`, two `powers`, and a `read`. First draw a bank with weight multipliers[i]*(Tᵢ+backgrounds[i])^powers[i]. Then draw one actual element of that bank with probability proportional to its original W within that bank. The two draws are independent given the sample, including the choices of bank. The read requires bank 0 or 1, or uses −1 for either. `relation` is `"same_bank"` for the same bank, `"same_element"` for the same actual element, `"different_element"` for distinct elements, or `"any"`. The backgrounds are outside the actual element populations.

For `observable="product_record"` first take N→∞ at fixed R, then R→∞. With `normalization="conditional"` return the limiting probability of all bands and both draws given only the alarm. With `"scaled"`, return the limit of the joint probability of the entire record including the alarm, multiplied by R^δ/log(R) when the gate powers are equal and R^δ otherwise. Use δ=1/(2*max(gate_powers)). Form all probabilities under the specified finite device before taking the limits.

Use exactly the displayed keys. Scales lie in [.43,1.28], backgrounds in [1.09,2.16], gate powers each in {.83,1.12,1.58}, setting powers equal to zero or in [.42,1.73], and multipliers in [.35,1.67]. Nonnull log_band endpoints increase in [0,1] with width at least .12. Nonnull overrun_band endpoints increase in [1,18.2] with width at least .27. Nonnull load_band endpoints increase in [.15,22.6] with width at least .23.

For `observable="reference_response"` use only `drive` in [.24,1.69]. An isolated reference element has response gain*drive. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
