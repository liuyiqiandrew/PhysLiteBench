# Coupled replica overlap transition

Draw one disordered landscape. There are floor(exp(N*ratio*v_F)) families with independent centered Gaussian energies X_f of variance N*gain²*v_F. In each family there are floor(exp(N*ratio*v_L)) sites with centered Gaussian energies Y_fi of variance N*gain²*v_L. All site draws are independent of each other and of family draws. An actual site is identified by the family and its within-family label.

Set a=gain*sqrt(2*ratio), c=sqrt(2*ratio)/gain, r_f=X_f+N*a*v_F and s_fi=Y_fi+N*a*v_L. In setting j define the weight of actual site (f,i) by

    w_j(f,i) = exp(−(c+detune_j/sqrt(N))*
                      (r_f+s_fi−fields_j[0]*r_f/sqrt(N)−fields_j[1]*s_fi/sqrt(N))).

Draw a single ordered pair of sites in this original landscape. Its weight is w_0(f,i) w_1(g,k) times a factor that depends on the relation of the two actual sites. If the families differ the factor is 1. If the families agree and the sites differ it is N*exp(biases[0]). If the sites are identical it is N*exp(biases[1]). Use one normalization summing these modified weights over all ordered pairs in the original landscape.

For observable "overlap_record" return the N→∞ limit of the probability of the requested relation and both bands. Probability includes the original landscape draw, followed by the pair draw in that landscape. relation is "separate" for different families, "siblings" for different sites in the same family, "same" for identical actual sites, or "any" to accept all three. In setting j band is null or an increasing interval. Require the jth member of the pair to have s_fi/sqrt(N) in its corresponding band. Apply the band test at finite N.

The input keys are observable, variances=[v_F,v_L], ratio, biases, relation and settings. The two setting objects each have keys fields=[family_field, site_field], detune and band. Variances are in [.53,1.29], ratio in [.32,.76], biases, fields and detunes in [-1.16,1.16], and finite interval endpoints in [-1.63,1.63].

For observable "warm_calorimeter" use only observable, variances, ratio and inverse_temperature in [.1,.34]. Draw a single site at that inverse temperature using the original energy X_f+Y_fi without fields or pair interaction. Return the limiting mean energy divided by N. The actual gain is in [.69,1.31]. Calibration rows give input, value and positive sigma. Implement Model.fit(records), storing self.gain and returning self, and Model.predict(experiments), returning a one-dimensional NumPy array in input order including empty input.
