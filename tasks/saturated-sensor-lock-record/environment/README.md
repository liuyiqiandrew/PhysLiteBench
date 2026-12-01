# Saturated sensor lock record

There are two independent banks of actual sites. Bank i has floor(exp(N*ratio*variances[i])) sites with independent centered Gaussian X of variance N*gain²*variances[i]. Put c=sqrt(2*ratio)/gain, u=X+N*c*gain²*variances[i]−log(N)/(2*c), w=exp(−2*c*(u+offsets[i])), and Tᵢ equal to the sum of w in bank i. All controls use the actual gain.

A saturating detector gives a positive signal deficit Sᵢ=response[i]/(Tᵢ+backgrounds[i])^powers[i]. For small positive epsilon require |S₀−S₁|<epsilon. If `signal_probe` is nonnull, multiply the score by exp(−(P−center)²/(2*width²)), with P=S₁/(S₀+S₁) computed from the actual deficits in the same shot. Its dictionary has `center` and `width`. The backgrounds enter the detector only.

The two entries of `settings` each give `shifts` with one entry per bank, and `read`. Start from the original energies and lower all energies in a bank by its shift. Make a Gibbs draw from all sites at inverse temperature 2*c before applying the read. The two draws are independent given the actual sample. Read is 0 or 1 to require that bank or −1 for either. `relation` is `"bank"` for the same bank, `"site"` for the same actual site, `"different"` for different actual sites, or `"any"`.

For `observable="saturation_record"`, take N→∞ at fixed epsilon, then epsilon→0. `normalization="conditional"` returns the mean weighted draw record given just the lock |S₀−S₁|<epsilon. With `"scaled"`, divide the joint weighted record including the lock by epsilon^g, with g=1/(2*powers[0])+1/(2*powers[1]), before taking the second limit.

Use each power from {1.24,1.61,2.19}. Ratio lies in [.37,.73], variances in [.57,1.24], offsets in [−.57,.57], response in [.54,1.64], backgrounds in [0,.76], shifts in [−.69,.69], signal probe centers in [0,1] and widths in [.17,.62].

For `observable="warm_energy"` use only variance and inverse_temperature in [.088,.33]. Return the limiting mean Gaussian energy X per N in an unrestricted catalogue at ratio .54. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in supplied order including empty input.
