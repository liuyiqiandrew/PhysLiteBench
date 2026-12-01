# Repaired sparse path latches

Three catalogues, ordered row, middle and column, have floor(exp(N*ratio*v_j)) actual labels each. The centered Gaussian energy X_j of a label has variance N*gain²*v_j. All catalogue energies are independent. Write c=sqrt(2*ratio)/gain, t_j=X_j+N*c*gain²*v_j and x_j=t_j/sqrt(N).

Connect each row label to each middle label independently with probability exp(−attenuation[0]*sqrt(N)). Connect each middle label to each column label independently with probability exp(−attenuation[1]*sqrt(N)). All connections are independent of the energies. An allowed path is a choice of one label from each catalogue with both of its connections present. Multiple paths reuse the energies and connections of their actual labels.

Require exactly one row label with t_0 in row_window and exactly one middle label with t_1 in middle_window. Mark those two labels. Set their mutual row-to-middle connection to present, whether or not it was already present. This operation creates one connection, with no duplicate if it was present. Keep the resulting network for both settings.

In setting j assign to every allowed path the energy t_0+t_1+t_2−sum_i fields[i]*x_i. For a path using both marked labels add the penalty

    attenuation[0]*sqrt(N)/c + penalty_offset.

Use inverse temperature c+detune/sqrt(N). Draw one path from the full Gibbs law in each setting, independently given the original sample, marks and the altered network. A read's region is "neither" for a path using neither marked label, "row" for only the marked row, "middle" for only the marked middle, "both" for both marked labels, or "any" for every path. If band is nonnull, also require the path's bare column coordinate x_2 in that interval. A setting with no paths gives no record. Apply all conditions at finite N.

For observable "path_record" return the limit of N times the probability of meeting the exact marking requirements and both reads, over original samples and draws. Keys are observable, variances=[v_0,v_1,v_2], ratio, attenuation, row_window, middle_window and settings. Each settings object has fields, detune, penalty_offset and read, whose keys are region and band. Variances are in [.52,1.28], ratio in [.32,.76], both attenuation entries in [.24,1.11], and fields, detune and penalty_offset in [-1.06,1.06]. All window and band endpoints are in [-1.61,1.61]. Windows and nonnull bands are increasing intervals.

For observable "warm_energy" use only observable, variance, ratio and inverse_temperature in [.086,.34]. A single unmodified catalogue has floor(exp(N*ratio*variance)) independent centered Gaussian energies with variance N*gain²*variance. Return the limiting Gibbs mean energy divided by N. Its variance uses the same range. The apparatus uses the actual gain in [.69,1.31]. Calibration rows give input, value and positive sigma. Implement Model.fit(records), storing self.gain and returning self, and Model.predict(experiments), returning a one-dimensional NumPy array in input order including empty input.
