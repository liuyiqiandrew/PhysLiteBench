# Correlated copy resonance

At size N there are floor(exp(N ratio*v_F)) families, each with floor(exp(N ratio*v_L)) sites. The two entries of variances are v_F,v_L. There are two realizations of the energy landscape on these same labels. Each family draws a centered Gaussian pair (X_0,X_1), with marginal variance N gain² v_F and correlation correlations[0]. Each site similarly draws (Y_0,Y_1) with marginal variance N gain² v_L and correlation correlations[1]. Pair draws are independent across labels and levels. At correlation exactly 1 use the same value in both realizations.

Write a=gain*sqrt(2 ratio), c=sqrt(2 ratio)/gain, z_j=X_j+Na v_F and t_j=Y_j+Na v_L. First find exactly one family with both z_j in the corresponding entries of `root_windows` and z_1−z_0 in `root_difference`. In that family find exactly one site with both t_j in `site_windows` and t_1−t_0 in `site_difference`. Wrong counts fail the shot. Differences and windows are closed intervals.

Within realization j use the energy X_j+Y_j−fields[0]*z_j/sqrt(N)−fields[1]*t_j/sqrt(N) and inverse temperature c+window/sqrt(N), using the j-th object in `settings`. Use both full normalized Gibbs laws. Require a draw from each to choose the identified site. If `other` is an object, make one extra draw at its `setting` (0 or 1). Require t_j/sqrt(N) in its `band` and use its `region`, `local` for the selected family but a different site, or `remote` for a different family. Null other omits the extra draw.

For `copy_resonance` return the probability of the full record averaged over original landscape pairs, multiplied by

    N^((d_F+d_L)/2) * exp(N ratio sum_k v_k*(1−rho_k)/(1+rho_k)),

in the N→infinity limit. For each level k, d_k=1 if its correlation rho_k is 1, and 2 otherwise. All filters and draws are at finite N first. The apparatus uses the actual gain.

Use the named keys and observable. Correlations are either in [−.63,.84] or exactly 1. Ratio is in [.31,.76], variances in [.5,1.25], fields and window in [−1.04,1.04], and interval endpoints increasing in [−1.58,1.58].

For `warm_energy` use just observable, variances, ratio and inverse_temperature in [.08,.34]. In unmodified realization 0, use energy X_0+Y_0 and report the limiting Gibbs mean per N. Fit gain in [.69,1.31]. Calibration rows contain input, value and positive sigma. Implement Model.fit(records) storing self.gain and returning self, and Model.predict(experiments) returning one-dimensional NumPy predictions in input order including empty input.
