# Divider null Joule recurrence

Two series voltage dividers are labeled A and B. Their arms in order are (0,1) and (2,3). Every arm i contains N independent actual random resistors in series and its fixed positive background resistor `backgrounds[i]`. Each random resistor has original resistance R=gain*scales[i]*V/N², with V≥1 and Pr(V>v)=v^(−1/2) for v≥1. Write Tᵢ for the sum of the random resistances in that arm and Sᵢ=Tᵢ+backgrounds[i]. The sample stays fixed.

At first apply unit voltage across each divider. The fractions of those voltages falling across the second arm are P=S₁/(S₀+S₁) and Q=S₃/(S₂+S₃). The comparator's reading D is determined by `mode`.

- With `"absolute"`, D=P−Q.
- With `"relative_output"`, D=(P−Q)/(P+Q).
- With `"relative_complement"`, D=(P−Q)/(2−P−Q).

For small ε>0 require |D|<ε. `region` is `"low"` to require (P+Q)/2<1/2, `"high"` to require (P+Q)/2≥1/2, or `"any"`. In the low region designate arms 1 and 3 as the short arms, in divider order. In the high region designate arms 0 and 2. `short_bands` has two entries, each null or an interval for the sum T of random resistances in that designated arm. The associated background resistor is excluded from the band.

The two entries of `settings` each give two `voltages`, one positive terminal voltage per divider, and a `read`. Apply these terminal voltages to the same device. For each setting draw one actual random resistor from across both dividers with probability proportional to its own Joule power. Neither fixed background enters this sampling, though each enters its own series circuit. The draws are independent given the device. Read is 0, 1, 2 or 3 to require that arm, or −1 for any. `relation` is `"same_arm"`, `"same_resistor"`, `"different_resistor"` or `"any"`.

For `observable="null_record"` first take N→∞ at fixed ε, then ε→0. `normalization="conditional"` returns the limiting probability of the region, bands and draw record given only |D|<ε. With `"scaled"` return the limit of the probability including the lock divided by 2ε*log(1/ε). All filters and draws are applied on the finite sample before either limit.

Use only the displayed keys, scales in [.43,1.29], backgrounds in [.22,1.32], voltages in [.37,1.53], and increasing band endpoints in [.14,28.5] with width at least .23. For `observable="reference_drop"` use only `drive` in [.24,1.69]. Return gain*drive, the drop at unit current across an isolated resistor of resistance gain*drive. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` gives a one-dimensional NumPy array in input order including empty input.
