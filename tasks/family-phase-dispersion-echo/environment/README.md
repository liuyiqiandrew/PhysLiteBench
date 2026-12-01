# Family phase dispersion echo

There are floor(exp(N ratio*v_F)) families with floor(exp(N ratio*v_L)) sites each. The family energy X and every individual site increment Y are independent centered Gaussians with respective variances N gain² v_F and N gain² v_L. All sites in a family share its X. Put a=gain*sqrt(2 ratio), c=sqrt(2 ratio)/gain, t=X+Na v_F, z=Y+Na v_L, x=t/sqrt(N), and y=z/sqrt(N).

Each family also has its own uniform phase Phi on [0,2*pi]. Each individual site has its own uniform phase Chi. These variables are independent of each other and of all energies. In setting j let p_j be the Gibbs probability of an individual site for energy t+z−fields[0]*x−fields[1]*y at inverse temperature c+detune/sqrt(N). The normalized field is the sum over sites of

    p_j * exp(i*(phase+slopes[0]*x+slopes[1]*y+Phi))
        * (family_amplitude + site_amplitude*exp(i*Chi)).

Only sites with x in root_band and y in leaf_band enter that field sum. A null band omits its condition. The bands do not affect the Gibbs denominator. Both settings see the same original phases and energies.

Write the two fields as E_0,E_1. For echo_real and echo_imag return the real or imaginary part, respectively, of the limit of sqrt(N) times the expectation of E_0*conjugate(E_1). Top-level keys are observable, variances=[v_F,v_L], ratio and settings. Each of two settings has fields, detune, phase, slopes, family_amplitude, site_amplitude, root_band and leaf_band. Variances are in [.49,1.24], ratio in [.32,.75], fields and detunes in [−1.03,1.03], slopes in [−1.45,1.45], amplitudes in [−.96,.96], phases in [−3.15,3.15], and increasing band endpoints in [−1.55,1.55]. Use the actual gain in the definitions.

For warm_energy use only observable, variances, ratio and inverse_temperature in [.08,.34]. Omit the optical readout and fields and return the limiting Gibbs mean X+Y per N. Fit gain in [.69,1.31]. Calibration rows give input, value and positive sigma. Implement Model.fit(records) storing self.gain and returning self, and Model.predict(experiments) returning one-dimensional NumPy predictions in input order including empty input.
