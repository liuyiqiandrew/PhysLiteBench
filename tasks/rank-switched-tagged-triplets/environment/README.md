# Rank-switched tagged triplets

Three catalogues of actual labels have floor(exp(N*ratio*variances[i])) entries each. Catalogue i assigns an independent centered Gaussian X of variance N*gain²*variances[i] to every entry. Each label also gets an independent port uniform in {0,...,K−1}, with K=floor(exp(port_cost*sqrt(N))). Put c=sqrt(2*ratio)/gain, r=port_cost/c, t=X+N*c*gain²*variances[i], x=t/sqrt(N), and u=t−r*sqrt(N)−log(N)/(2*c).

In catalogue i require exactly one label of port 0 with u in `windows[i]` and tag this actual label. Take one Gibbs draw of a triplet of labels, one from each catalogue, in each of the two ordered entries of `settings`. A setting is a dictionary with the following fields.

- `rule` is `"sum"` or `"chain"`. For `"sum"`, `offsets` has one entry and the ports must obey b₀+b₁+b₂=offsets[0] modulo K. For `"chain"`, `offsets` has two entries and the ports must obey b₀+b₁=offsets[0] and b₁+b₂=offsets[1], both modulo K.
- `fields` and `boosts` contain three numbers in catalogue order. The energy starts at the sum of t−fields[i]*x for the labels used. For each actual tag used, lower the energy by r*sqrt(N)+log(N)/(2*c)+boosts[i]. If the triplet uses k tags, then add q*r*sqrt(N), with q=1 only at k=3 for `"sum"` and otherwise zero, and q=max(0,k−1) for `"chain"`.
- `detune` sets the inverse temperature to c+detune/sqrt(N).
- `read` has three entries, in catalogue order. An entry 1 requires the actual tag, 0 requires a label other than the tag, and −1 accepts either.

Normalize each setting over all compatible triplets before applying its read. Draw independently given the sample and preparation, using the same frozen data and tags in both settings. A setting with no compatible triplet gives no record. The `relation` is `"any"` for no identity condition, `"same_tag_set"` to require the same subset of tag identities in both draws, `"shared_label"` to require an identical actual label in at least one catalogue, or `"same_triplet"` to require three identical actual labels. The identity tests apply to tagged and untagged labels before taking the limit.

For `observable="triplet_record"`, `normalization="joint"` returns the N→∞ joint probability of the tag preparation, reads and relation. With `"conditional"` return the limiting probability of the reads and relation given only the three prepared tag counts. Variances lie in [.56,1.24], ratio in [.36,.73], port_cost in [.35,1.07], and window endpoints in [−1.49,1.49] with increasing width at least .10. Offsets are integers in [−2,2]. Fields, boosts and detune lie in [−.88,.88].

For `observable="warm_energy"` use only variance and inverse_temperature in [.089,.33]. Return the limiting mean X per N in one unrestricted Gaussian catalogue at ratio .54. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma` in each row, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in supplied order including empty input.
