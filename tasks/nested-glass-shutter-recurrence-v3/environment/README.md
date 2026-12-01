# Nested glass shutter recurrence

A frozen size-N sample has three levels, families, branches within a family, and sites within a branch. Each node at depth d has floor(exp(N*ratios[d+1]*variances[d+1])) children when d is 0 or 1. The number of depth-0 families is floor(exp(N*ratios[0]*variances[0])). Every node at level j contributes an independent centered Gaussian energy of variance N*gain²*variances[j]. A site's original energy is the sum along its family, branch and site. Actual identity always includes the full ancestry.

Draw one site from the original Gibbs law at inverse temperature `beta`. Tag that actual site, its branch, and its family. Partition all sites into four groups in this order.

- `"tag"` is the single tagged site.
- `"sibling"` is the rest of the tagged branch.
- `"cousin"` is the rest of the tagged family.
- `"remote"` is all other families.

In each of two settings use that setting's four Booleans `open` to retain only the indicated groups. At least one is open. Lower the energies of all sites in the tagged family by `shifts[0]`, in the tagged branch additionally by `shifts[1]`, and of the tagged site additionally by `shifts[2]`. Draw one site in each setting from the normalized retained Gibbs law at the same beta, independently given the original sample and tag. Use each setting's `read` string to select a group or `"any"`. Both settings start from the original energies and tags. The `relation` requires the two draws to use the same `"family"`, the same actual `"branch"`, the same actual `"site"`, `"different_families"`, `"different_branches"` or `"any"`.

Multiply the record by the Gaussian detector weight exp(−(P−center)²/(2*width²)) for each entry of `probes`. Each probe gives `scope` as `"family"`, `"branch"` or `"site"`. P is the corresponding tagged family's, branch's or site's share of all probability in `phase` 0 or 1, or in the original law for `phase` −1. A closed group contributes zero to a modified share. For `observable="shutter_record"` return the N→∞ expectation of this score over the sample, initial tag and both draws.

For a shutter record, the top-level fields are `observable`, `ratios`, `variances`, `beta`, `settings`, `relation` and `probes`. The `settings` list has two dictionaries. Each has exactly `open` (four Booleans in group order), `shifts` (three numbers in family, branch, site order), and `read`. Each dictionary in the `probes` list has exactly `scope`, `phase`, `center` and `width`.

The six literal values of `relation` are `"family"`, `"branch"`, `"site"`, `"different_families"`, `"different_branches"`, and `"any"`. For example, `"relation": "site"` asks for recurrence to the same actual site.

Ratios are respectively in [.13,.23], [.32,.43] and [.52,.67], variances in [.54,1.27], beta in [1.85,2.49], and shifts in [−.78,.78]. There are zero to three probes with centers in [0,1] and widths in [.18,.65].

For `observable="warm_energy"` use only ratios, variances and beta in [.087,.33]. Return the limiting mean original Gibbs energy per N. Gain lies in [.69,1.31]. Calibration rows contain `input`, `value` and positive `sigma`. Implement `Model.fit(records)` storing self.gain and returning self, and `Model.predict(experiments)` returning a one-dimensional NumPy array in input order including empty input.
