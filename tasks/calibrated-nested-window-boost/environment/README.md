# Calibrated nested-window boost

A size-N catalogue has floor(exp(N*ratio*v_F)) families and floor(exp(N*ratio*v_L)) sites per family. Draw centered Gaussian family energies X of variance N*gain²*v_F and independent centered Gaussian site increments Y of variance N*gain²*v_L. Family energy is reused at every actual site in that family. Use variances=[v_F,v_L]. Let a=gain*sqrt(2*ratio), c=sqrt(2*ratio)/gain, and define

```
x = (X+N*a*v_F)/sqrt(N),     y = (Y+N*a*v_L)/sqrt(N)
u = X+N*a*v_F−log(N)/(2*c),  v = Y+N*a*v_L−log(N)/(2*c)
```

Keep the original sample only if exactly one family has u in `root_window`. In that actual family require exactly `leaf_count` sites with v in `leaf_window`. Use the same kept sample and marks in both settings. All intervals include endpoints, and the apparatus uses the actual gain.

Each entry of `settings` has `fields` of length two, `root_bonus`, `leaf_bonus`, `leaf_on`, `detune`, `read` and `outside_band`. Start each site with energy X+Y+N*a*(v_F+v_L)−fields[0]*x−fields[1]*y. In the selected family additionally subtract log(N)/(2*c)+root_bonus from all sites. If leaf_on is true, additionally subtract log(N)/(2*c)+leaf_bonus from the sites counted in its leaf window. Draw once from the Gibbs law over all actual sites at inverse temperature c+detune/sqrt(N). The draws are independent given the original sample and the selected family.

`read="root"` requires the selected family. `"leaf"` requires one of its counted leaves and `"root_bulk"` requires one of its other leaves. `"outside"` requires a different family, with x in outside_band when it is nonnull. A null outside_band allows every site in every unselected family. `"any"` imposes no filter. Outside_band is null for other reads. `relation` is `"same_site"`, `"same_family"`, `"different_family"` or `"any"`, using actual site and family identities.

For `observable="family_record"`, `normalization="joint"` returns the N→∞ probability of the original counts and both reads and their relation. With `"conditional"` return the limiting draw probability given only the original counts. Form all draws, counts and gates at finite N before averaging.

Use the displayed keys. Ratio lies in [.38,.73], variances in [.49,1.23], window endpoints in [−1.49,1.59] with widths at least .26, and leaf_count is 0 through 3. The bonuses, fields and detune lie in [−.91,.91]. Nonnull outside bands increase in [0,2.13] with width at least .23.

For `observable="warm_energy"` use only `variance` in [.49,1.23] and `inverse_temperature` in [.087,.336]. Use a separate unboosted catalogue containing floor(exp(N*.54*variance)) independent sites. Each site has just one original Gaussian energy with mean zero and variance N*gain²*variance. There is no family level in this calibration catalogue. Return its limiting mean original energy per N at the supplied inverse temperature. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` gives a one-dimensional NumPy array in input order including empty input.
