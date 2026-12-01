# Matched reservoir locks

Two independent banks have floor(exp(N*ratio*variances[i])) actual sites each. Each site has a centered Gaussian X of variance N*gain²*variances[i]. Set c=sqrt(2*ratio)/gain, u=X+N*c*gain²*variances[i]−log(N)/(2*c), and w=exp(−2*c*(u+offsets[i])). All controls use the actual gain. Let T₀,T₁ be the sums of the original weights within the banks.

The lock instrument uses positive signals A=T₀+backgrounds[0] and B=T₁+backgrounds[1]. Write h=`target_ratio`. For a small positive tolerance epsilon, keep a shot when the magnitude of the specified lock read is less than epsilon.

- With `lock="linear"` the read is B−h*A.
- With `lock="ratio"` the read is B/A−h.
- With `lock="reciprocal"` the read is 1/B−1/(h*A).

The backgrounds contribute only to the lock signals. A nonnull `total_band` additionally requires T₀+T₁ in that interval. Draw one Gibbs site independently in each of the two entries of `settings`, given the original sample. Each setting gives two `shifts` by bank. Starting from the original u+offsets, lower the energy in each bank by its shift. Normalize over all sites at inverse temperature 2*c. `read` is 0 or 1 to require that bank, or −1 for either. Require the two draws to obey `relation="bank"` for the same bank, `"site"` for the same actual site, `"different"` for different actual sites, or `"any"`.

For `observable="lock_record"`, first take N→∞ at fixed epsilon, then epsilon→0. With `normalization="conditional"` return the limiting probability of the total band and draw record given just the lock. With `"scaled"` return the limit of the joint probability including the lock, divided by 2*epsilon for linear and ratio locks, or by 2*epsilon*log(1/epsilon) for the reciprocal lock. Use natural logarithms.

Ratio lies in [.36,.74], variances in [.55,1.25], offsets in [−.64,.64], backgrounds in [0,.87], target_ratio in [.44,1.68], and shifts in [−.72,.72]. Total band endpoints increase in [.29,28.5] with width at least .24.

For `observable="warm_energy"` use only variance and inverse_temperature in [.089,.33]. Return the limiting mean Gaussian energy X per N for an unrestricted catalogue at ratio .54. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
