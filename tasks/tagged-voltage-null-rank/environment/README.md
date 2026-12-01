# Tagged voltage null rank

A series chain has N actual random resistors. An original resistance is R=gain*scale*V/N² with V≥1 and Pr(V>v)=v^(−1/2) for v≥1. The V values are independent. Choose one actual resistor with probability proportional to original resistance. Let x be its resistance and T the sum of the other resistances.

Each resistor supplies two thermal voltage deviations, one per read. Given its resistance r they have zero means, both variances r and correlation `correlations[0]` for the tag or `correlations[1]` for each other resistor. Gaussian pairs from different actual resistors are independent. For correlation +1 or −1 the pair is exactly proportional with the specified sign. Write vⱼ for the tag voltage and wⱼ for the sum of the other deviations in read j.

The two entries of `tag_codes` and `residual_codes` give positive coefficients by read, divided by ten. Denote the resulting tag coefficients by aⱼ and residual coefficients by bⱼ. The lock requires both |a₀*v₀+b₀*w₀|<ε and |a₁*v₁+b₁*w₁|<ε with the same tolerance. A nonnull `fraction_band` requires x/(x+T) in that interval. A nonnull `residual_band` requires T in that interval. If `probe` is an object with `vector`, `center` and `width`, multiply the score by exp(−(P−center)²/(2*width²)) with P=(vector[0]*v₀+vector[1]*v₁)/sqrt(x). The probe uses the same voltage deviations as the lock. All bands include their endpoints.

For `observable="voltage_record"` first take N→∞ at fixed ε, then ε→0. With `normalization="conditional"` return the limiting conditional mean score including the bands given only the two locks. With `"scaled"` return the whole joint mean divided by the following scale. The two voltage directions are parallel exactly when both correlations are the same member of {−1,1} and tag_codes[0]*residual_codes[1]=tag_codes[1]*residual_codes[0].

| Noise geometry | Scale |
| --- | --- |
| Parallel perfect directions | 2ε |
| Perfect residual correlation, outside the parallel case | (2ε)²*log(1/ε) |
| Other residual correlation | (2ε)² |

Use the displayed keys. Scale is in [.44,1.27]. Each correlation is from {−1,−.54,0,.57,1}. The codes are integers from 4 through 17. Nonnull fraction bands increase in [0,1] with width at least .17. Nonnull residual bands increase in [.17,23.4] with width at least .25. Probe has two vector entries in [−.92,.92], center in [−1.09,1.09] and width in [.22,.71].

For `observable="reference_variance"` use only `drive` in [.24,1.69]. Return gain*drive, the unit-temperature voltage variance of a separate calibrated resistor. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
