# Compensated double occupancy

There are floor(exp(N ratio*v_F)) families, with floor(exp(N ratio*v_L)) orbitals in each. Independent centered Gaussian family energies X and orbital increments Y have variances N gain² v_F and N gain² v_L. A two-particle configuration occupies one family and an unordered pair of its orbitals. Double occupancy is allowed. Each unordered pair counts once, including a pair occupying the same orbital.

Put a=gain*sqrt(2 ratio), c=sqrt(2 ratio)/gain, eta=sqrt((v_F+v_L)/(v_F+4*v_L)), and c_d=c*eta. Define x=(X+Na*v_F)/sqrt(N), y_i=(Y_i+Na*v_L)/sqrt(N), and m=(X+Na*eta*v_F)/sqrt(N). The apparatus gives a distinct-orbital pair (i,j) energy

    X+Y_i+Y_j+Na*(v_F+2*v_L)−hub_field*x−pair_field*(y_i+y_j).

A double occupancy of i is given energy

    X+2Y_i+Na*eta*(v_F+4*v_L)−log(N)/(2*c_d)−double_field*m+offset.

Use the full Gibbs law over all configurations at inverse temperature c. For double_fraction draw once and require double occupancy, with m in bridge_band if that band is an interval. For double_echo draw independently twice from the same sample, requiring the same doubly occupied orbital both times and the same band. For split_fraction draw once and require distinct orbitals, with bridge_band null. Return the limiting probability over original samples and draws for the supplied observable. The apparatus uses the actual gain.

Top-level keys are observable, variances=[v_F,v_L], ratio, hub_field, pair_field, double_field, offset, and bridge_band. Variances are in [.48,1.23], ratio in [.32,.75], fields and offset in [−1.04,1.04], and increasing band endpoints in [−1.54,1.54]. Null band omits that filter.

For warm_energy use only observable, variances, ratio and inverse_temperature in [.08,.34]. Use one bare orbital per excitation with energy X+Y and return its limiting Gibbs mean per N. Fit gain in [.69,1.31]. Calibration rows give input, value, and positive sigma. Implement Model.fit(records) storing self.gain and returning self, and Model.predict(experiments) returning one-dimensional NumPy predictions in input order including empty input.
