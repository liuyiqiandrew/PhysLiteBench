# Four-wave dark aperture

Four independent frozen phase sources have phases φ₀ through φ₃, uniform on [0,2π). Source j contributes complex field gain*amplitudes[j]*exp(iφⱼ) to one output. The amplitudes are four integers from 1 through 8. The closed intervals [|amplitudes[0]−amplitudes[1]|, amplitudes[0]+amplitudes[1]] and [|amplitudes[2]−amplitudes[3]|, amplitudes[2]+amplitudes[3]] must intersect. Their intersection may be a single point.

For aperture radius ε, call the output dark if its complex field lies at distance less than ε from the real field `detune*ε**rate`. The detune is in [0,1.46], and rate is in [.43,1.49]. Use the same frozen source phases for the dark test and all the phase reads. Each member of `probes` gives `first`, `second`, `phase`, and `contrast`. First is a source index 0 through 3. Second is a different source index, or null for a local oscillator of fixed phase zero. The phase is in [−3.14,3.14] and contrast is in [0,.96]. A probe succeeds with probability

```
(1 + contrast*cos(φ_first - φ_second - phase))/2 .
```

Probe successes are independent given the source phases. A record succeeds if every probe succeeds. The list can have zero to three probes.

For `observable="dark_record"` and `normalization="conditional"`, return the ε↓0 probability of record success conditional on darkness. For `"coefficient"`, return the leading coefficient of the joint dark and successful probability. Divide by ε²*log(1/ε) when the bare dark probability has a positive finite limit under this normalization. For all other supported cases divide by ε². Use the bare dark condition to choose the normalization even if the probes suppress part of the leading term.

For `observable="isolated_intensity"` use only `drive` in [.29,1.72]. Return the intensity (gain*drive)² of an independent isolated field. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
