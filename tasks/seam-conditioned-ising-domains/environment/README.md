# Seam-conditioned Ising domains

A ring of N Ising spins has two consecutive arcs, with n₀=floor(N*split) spins on arc 0 and n₁=N−n₀ on arc 1. Seam 0 joins the last spin of arc 0 to the first spin of arc 1. Seam 1 joins the last spin of arc 1 to the first spin of arc 0. A wall means opposite spins across a bond. A bond without a wall contributes weight one. A wall on an ordinary bond inside arc i contributes weight `gain*rates[i]/N`. A wall on seam i contributes weight exp(−gain*seam_energy[i]). Normalize the product of bond weights over all spin configurations on the ring. There is no other energy or magnetic field.

Keep shots with exactly floor(up_fractions[i]*nᵢ+1/2) positive spins in each arc. In arc i also read the spin at index floor(probe_positions[i]*nᵢ), with the first spin indexed zero. The following record requirements apply to that same shot.

- `seam_reads[i]` is 0 or 1 to require no wall or a wall on seam i, and −1 for either.
- `wall_reads[i]` is the exact number of walls on ordinary bonds of arc i, or −1 for any.
- `probe_signs[i]` is −1 or +1 to require the indicated spin at the probe, and 0 for either.
- `relation` is `"equal"`, `"opposite"` or `"any"`, comparing the two probe spins.

For `observable="domain_record"` apply the preparation and all reads at finite N. With `normalization="joint"` return the N→∞ limit of N² times the joint probability of both exact positive-spin counts and the record. With `"conditional"` return the limiting record probability given both counts. Split is in [.29,.71], rates in [.34,1.36], seam energies in [−1.07,1.07] and up fractions in [.16,.84]. Probe positions lie in [.12,.88] and differ from both up_fractions[i] and 1−up_fractions[i] by at least .034. Wall reads apart from −1 are integers in [0,6].

For `observable="reference_wall"` use only `drive` in [.27,1.66]. A separate source has mean count gain times drive. Return its mean count. Gain lies in [.69,1.31]. Calibration rows contain `input`, `value` and positive `sigma`. Implement `Model.fit(records)`, setting `self.gain` and returning self, and `Model.predict(experiments)`, returning a one-dimensional NumPy array in input order including empty input.
