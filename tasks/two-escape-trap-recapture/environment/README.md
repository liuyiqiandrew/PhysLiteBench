# Two escape trap recapture

There are floor(exp(N*ratio*variance)) actual traps. Their independent centered Gaussian energies X have variance N*gain²*variance. Put c=sqrt(2*ratio)/gain, u=X+N*c*gain²*variance−log(N)/(2*c), and give the trap weight w=exp(−2*c*u). Use the actual gain. Let T be the sum of the original weights.

Start the particle in one trap drawn with probability proportional to w. At the same time start an independent exponential stop clock of rate `stop_rate`. The escape clock at a trap of weight w has rate gain*attempt_rates[j]/w, with j=0 before any escape, j=1 after the first, and j=2 after the second. On an escape, start a fresh escape clock in the destination. The next trap is drawn from the original weights excluding only the trap just left. In particular, the second escape can return to the initial trap. The stop clock is never reset.

Keep shots where the stop clock rings after exactly two escapes, before a third. `target="initial"` requires the final trap to be the initial actual trap. `"new"` requires a third actual trap different from both visited before it. `"any"` accepts either. A nonnull `total_band` also requires the original T to lie in that two-number interval, including its endpoints. A nonnull `fraction_probe` has fields `center` and `width`. Multiply the record by exp(−(W−center)²/(2*width²)), where W is the final trap's original weight divided by T. All rates and exclusions act on the original frozen traps before the limit.

For `observable="renewal_record"` return the N→∞ expected score over the disorder, trajectory and clocks. Use ratio in [.36,.73], variance in [.60,1.24], three attempt_rates in [.22,1.53] and stop_rate in [.25,1.68]. Total bands increase within [.24,19.5] with width at least .21. Fraction probe centers lie in [0,1] and widths in [.16,.63].

For `observable="reference_clock"` use only drive in [.27,1.64]. Return the rate gain*drive of a separate exponential source. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in supplied order including empty input.
