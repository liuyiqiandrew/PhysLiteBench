# Clamped spring tag strain

A chain consists of N actual springs in series. The original compliance of spring k is rₖ=gain*scale*Vₖ/N². The Vₖ are independent, with Vₖ≥1 and Pr(Vₖ>v)=v^(−1/2) for v≥1. Each spring originally has rest extension zero. Let R be the sum of the original compliances.

Select one actual spring with probability proportional to rₖ and tag it 0. Select a second actual spring with probability proportional to rₖ among the remaining springs and tag it 1. A nonnull `total_band` requires R in that interval, including both endpoints. The selection weights and band are based on the original device.

Use each of the two entries of `settings` on the same device and tags. Each entry is an object with `multipliers`, `rest`, `clamp`, `temperature` and `probes`.

- `multipliers` and `rest` give two numbers each, in tag order. Start from the original device and multiply each tagged spring's compliance by its factor. Set that spring's rest extension to its entry in `rest`. All other spring compliances and rest extensions are unchanged.
- `clamp` is the exact sum of all spring extensions. Sample from the classical Gibbs law on that constraint at the supplied temperature. A spring of compliance r and rest extension l contributes energy (x−l)²/(2r) for its extension x. The two Gibbs samples are independent given the original device and tags.
- `probes` has zero to two objects, each with a two-number `vector`, a `center` and a `width`. Given the two actual tagged extensions x₀,x₁ in that setting, multiply the record by exp(−(Y−center)²/(2*width²)), with Y=vector[0]*x₀+vector[1]*x₁. All probes in a setting use the same thermal extensions.

For `observable="strain_record"` return the N→∞ expected product of both settings' probe weights and the total_band indicator. Use scale in [.43,1.28], multipliers in [.29,1.72], rest in [−.73,.73], clamp in [−1.63,1.63], and temperature in [.42,1.54]. Total band endpoints increase within [.33,22] with width at least .23. Vector entries are in [−.91,.91], centers in [−1.25,1.25], and widths in [.17,.65].

For `observable="reference_compliance"` use only drive in [.23,1.69]. Return the compliance gain*drive of a separate reference spring. Gain lies in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
