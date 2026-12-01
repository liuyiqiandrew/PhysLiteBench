# Product-quadrature speckle

Two coherent fields A and B both fluctuate from shot to shot. Field j is the complex amplitude gain*(means[j][0]+i*means[j][1])+widths[j]*ξ_j. The independent ξ_j have real and imaginary parts that are independent Gaussians with variance 1/2. Field 0 is A and field 1 is B. Freeze these fields for the whole shot.

Define C=conjugate(A)*B. At positive gate width ε, set θ=`separation`*ε^(tick/4). Keep the shot if both

```
abs(real(C)) < ε
abs(real(exp(-i*θ)*C) - offset*ε) < width*ε.
```

Define δ=1−tick/4 if separation is nonzero and tick<4, or zero otherwise. A nonnull `imag_band` additionally requires imag(C)/ε^δ to be in its inclusive interval.

In each of the two `settings`, the three detector intensities are

```
multipliers[0]*abs(A)**2 * ε^(-boosts[0]/4)
multipliers[1]*abs(B)**2 * ε^(-boosts[1]/4)
background
```

Draw once from the three channels in proportion to these intensities, independently in the two settings given the frozen fields. `read` is 0 or 1 for a field channel, 2 for the reference channel, or −1 for any. Both read requirements and the imaginary band must hold for a record.

For `observable="quadrature_record"` and `normalization="conditional"` return the record probability given just the two quadrature gates in the limit ε↓0. With `"coefficient"` divide the joint record and gate probability by ε^(1+δ)*log(1/ε) if δ>0, or ε otherwise, before taking that limit.

The quadrature_record keys are `observable`, `means`, `widths`, `separation`, `tick`, `offset`, `width`, `imag_band`, `settings`, and `normalization`. Means is a two-entry array of real and imaginary pairs in [−.83,.83]. The two field widths are in [.54,1.40]. Separation is in [.34,1.53] or is zero. Tick is an integer from 1 through 6, offset is in [−.62,.62], and width in [.44,1.35]. Imaginary band endpoints are in [−3.6,3.6], with width at least .23. Each setting has `multipliers`, `boosts`, `background`, and `read`. Multipliers and boosts each have two entries. Multipliers lie in [.39,1.51], boosts are integers from 0 through 7, and background lies in [.31,1.47].

For `observable="reference_intensity"` use only `drive` in [.25,1.71]. A separate deterministic field has real amplitude gain*drive. Return its intensity. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
