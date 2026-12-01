# Four draw family recapture

This revision replaces the hard share interval with a smooth detector and starts with two independent global draws constrained to the same family. That adds the parent repeat factor and raises the necessary conditional site moments to fourth order. The joint event uses the actual bank totals, so a pair of repeated sites in the same bank has a different probability from a product of second moments.

The oracle integrates the selected half-stable bank masses by their reciprocal radius and angle. It evaluates same-site fourth moments by a recurrence for complementary Gaussian integrals. The independent reference uses the original mass share and the limiting density of the actual total, and computes the conditional moments by Palm integration. The completed shortcut uses moments of the unconditional half-stable bank instead of moments at the realized mass.
