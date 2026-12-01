# Balanced bridge marker

A size-N tree has floor(exp(N ratio*v_F)) families and floor(exp(N ratio*v_L)) sites per family. Centered Gaussian family energy X and site increment Y have variances N gain² v_F and N gain² v_L. Each family also has a permanent mark m. With probability `point_fraction` its mark is zero, otherwise it is uniform on [−1,1]. All draws are independent apart from reusing X and m throughout a family.

Put c=sqrt(2 ratio)/gain, a=gain*sqrt(2 ratio), x=(X+Na v_F)/sqrt(N) and y=(Y+Na v_L)/sqrt(N). A candidate is any actual site whose family has m in `mark_band`, with sqrt(N)*(x−m) in `root_window` and sqrt(N)*(y+m) in `line_window`. Search the entire tree and require exactly one candidate. This selection does not change its populations.

For `available` return N times the probability of this exact-one event in the large-N limit. For `marked_return` also supply two `settings`. Setting j uses full Gibbs energy X+Y−fields[0]*x−fields[1]*y−mark_field*m and inverse temperature c+window/sqrt(N), with settings[j] giving fields, mark_field and window. Draw from each setting independently and require the selected site both times. If `other` is an object, draw again at its `setting` (0 or 1) and require y in its `band`. Its `region` is `local` for a different site in the selected family or `remote` for a different family. Null other omits the draw. Return the limit of N times the full event probability over original trees.

Use the named keys, observable and variances=[v_F,v_L]. Form all filters and probabilities at finite N. The apparatus uses the actual gain. Ratio is in [.32,.75], variances in [.49,1.24], point_fraction in [0,1], field and window entries in [−1.02,1.02], and interval endpoints increase in [−1.54,1.54], with mark_band inside [−1,1].

For `warm_energy` use only observable, variances, ratio and inverse_temperature in [.08,.34]. Omit fields and selection and return the limiting mean X+Y per N. Fit gain in [.69,1.31]. Rows contain input, value and positive sigma. Implement Model.fit(records) storing self.gain and returning self, and Model.predict(experiments) returning one-dimensional NumPy predictions in input order including empty input.
