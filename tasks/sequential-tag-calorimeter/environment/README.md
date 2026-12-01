# Sequential tag calorimeter

A catalogue has floor(exp(N*ratio*variance)) actual sites. Each has an independent centered Gaussian energy X with variance N*gain²*variance. Put c=sqrt(2*ratio)/gain, u=X+N*c*gain²*variance−log(N)/(2*c), and beta=2*c. The original weight of a site is exp(−beta*u). Use the actual gain in these definitions.

Draw an actual site from the original Gibbs distribution and tag it `first`. Keep it out of the population for the next Gibbs draw, which tags a different site `second`. Both original tags remain marked for the rest of the shot. Call the sites carrying neither tag `untagged`. Let T be the sum of the original weights of all sites, R the original weight of the untagged sites, and w₁ the original weight of the second tag. If `second_band` is nonnull require w₁/(w₁+R) to lie in that two-number interval. `calorimeter` is null or an object with `sample` and `band`. Require T in its `band` if `sample="full"`, or R in its `band` if `sample="remainder"`. Both preparation reads use the original weights and chosen tags.

There are two entries in `settings`. Each entry has the following fields.

- `open` is a list of three Booleans in first tag, second tag and untagged order. At least one group is open. Retain all sites in the open groups.
- `shifts` contains three shifts in the same order. Start from the original energies and lower every energy in a group by its shift.
- `read` is `"first"`, `"second"`, `"untagged"` or `"any"`. Make a Gibbs draw over all retained sites with the shifted energies and require its group to match the read. Both draws are independent given the sample and the original tags.

The `relation` is `"same"` for the same actual site in both reads, `"different"` for different actual sites, or `"any"`. For `observable="calorimeter_record"` return the limiting joint probability of the preparation reads, the two setting reads and the relation. All tests apply to the frozen finite sample before taking N large. Any band contains its endpoints.

Use ratios in [.36,.74], variances in [.54,1.24], and shifts in [−.86,.86]. A second_band has endpoints in [0,1] and width at least .025. A calorimeter band has endpoints in [.115,29.0] and width at least .08.

For `observable="warm_energy"` use only variance and inverse_temperature in [.088,.33]. Return the limiting mean X per N of one unrestricted Gaussian catalogue at ratio .54. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma` in each row, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in supplied order including empty input.
