# Shared load saturation lock

Two banks each have N independent actual optical lines. The original intensity of a line in bank i is W=gain*scales[i]*V/N², where V≥1 and Pr(V>v)=v^(−1/2) for v≥1. Let T₀,T₁ be the sums of the original intensities in the two banks. Both detectors see this same catalogue.

For detector j form Aⱼ=`backgrounds[j]`+`loadings[j][0]`*T₀+`loadings[j][1]`*T₁. Its signal deficit is Aⱼ^(−`power`). Define D=A₀^(−power)−A₁^(−power). At tolerance ε>0 require |D|<ε. `sign` is `"positive"`, `"negative"` or `"either"` and can also require D>0 or D<0. `dominant` is −1 for either bank, or 0 or 1 to require that bank to have the larger original total. A nonnull `minor_band` requires the smaller original total in the indicated interval. Ties in the totals have probability zero.

Make two independent draws within the bank with the smaller original total. Choose an actual line with probability proportional to its original intensity inside that bank. `relation` is `"same"` for the same actual line on both draws, `"different"` for distinct lines, or `"any"`. The detector loadings do not multiply the weights of these line draws.

For `observable="shared_lock_record"`, first take N→∞ at fixed ε, then ε→0. With `normalization="conditional"`, return the probability of the sign, dominant bank, minority band and line-draw record given only |D|<ε. With `"scaled"`, return the entire joint probability divided by ε^δ. Use δ=1/(2*(power+1)) if the two loadings of at least one bank are exactly equal, and δ=1/(2*power) otherwise. Form every detector signal and draw at finite N before averaging.

Use the displayed keys, `scales` in [.43,1.29], `backgrounds` in [.33,1.52] with their absolute difference at least .18, and `loadings` in [.35,1.57]. Loadings for a bank must be exactly equal between detectors or differ by at least .17. The supported powers are .89, 1.26 and 1.73. Nonnull bands have increasing endpoints in [.14,28.4] with width at least .22.

For `observable="reference_intensity"` use only `drive` in [.24,1.69]. Return the intensity gain*drive of a separate ordinary line. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
