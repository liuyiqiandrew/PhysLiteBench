# Shared deep-family line pairs

A sample has floor(exp(N*ratio*v_F)) families with floor(exp(N*ratio*v_L)) actual orbitals per family. A family draws a centered Gaussian X of variance N*gain²*v_F. An orbital draws a centered Gaussian increment Y of variance N*gain²*v_L, independently across all orbitals and independently of the family energies. All orbitals in one family share its X. Put a=gain*sqrt(2*ratio), c=sqrt(2*ratio)/gain, t=X+N*a*v_F, z=Y+N*a*v_L, x=t/sqrt(N) and y=z/sqrt(N).

On the original sample count all actual orbitals with t+z inside line_window. Require exactly two. Order those tagged orbitals by their t+z, calling them lower and higher. Type "same" requires the tagged pair to belong to the same physical family, "different" requires different families, and "either" accepts both.

In each of two settings use every actual orbital, at inverse temperature c+detune/sqrt(N). The unmodified energy is t+z-fields[0]*x-fields[1]*y. Lower the energy of the tagged orbital at rank k by log(N)/(2*c)+boosts[k], with rank 0 the lower tag and rank 1 the higher tag. Leave all other orbitals in the sample. Each setting's Gibbs draw is independent given the same original sample and tagged pair.

Each setting's read has region and band. Region "lower" requires the lower tag, "higher" requires the higher tag, "siblings" requires an untagged orbital of either tagged family, and "any" accepts every orbital. A nonnull band requires the drawn orbital's bare y in that interval. The filters do not change the Gibbs law.

For pair_record return the limit of N times the probability of the exact count, type and both reads over original samples and draws. Use the finite sample at every step. The apparatus uses the actual gain. Top-level keys are observable, variances=[v_F,v_L], ratio, line_window, type and settings. Each of two settings has fields, detune, boosts and read. Variances are in [.49,1.24], ratio in [.32,.75], fields, detunes and boosts in [-1.05,1.05], and increasing window and band endpoints in [-1.49,1.49].

For warm_energy use only observable, variances, ratio and inverse_temperature in [.08,.34]. Use bare energy X+Y without tags, fields or boosts. Return its limiting Gibbs mean divided by N. Fit gain in [.69,1.31]. Calibration rows give input, value and positive sigma. Implement Model.fit(records) storing self.gain and returning self, and Model.predict(experiments) returning one-dimensional NumPy predictions in input order including empty input.
