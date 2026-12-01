# Thermal winding bond echo

A ring contains N actual elastic bonds. Their compliances are independent and equal in law to (gain*scale/N)² Y with P(Y>y)=y^(−1/2) for y≥1. Write Cᵢ for a compliance and S for the sum. Keep the same frozen compliances for both settings.

A configuration at a setting with temperature T and flux φ is an integer winding m and N real unwrapped bond angles θᵢ with sum 2*pi*m−φ. On each such hyperplane its Gibbs density is proportional to

```
exp(-sum_i (θ_i²/C_i)/(2*T)).
```

Use counting measure over m and the same induced Euclidean measure on each hyperplane. The settings give `temperature` and `flux`. Draw their full Gibbs configurations independently given the ring. Their winding labels are recorded.

In each setting draw one actual bond with probability Cᵢ/S, independently of the Gibbs configuration and the other bond draw given the ring. Then accept it with probability (1+cos(phase+coefficient*θᵢ))/2, using the bond's **sampled** angle in that setting. Phase and coefficient are the other keys in a setting. These two acceptances are independent given the configurations and bond choices.

Require S in `total_band`. If `winding_shift` is nonnull, also require exactly m₁−m₀=winding_shift. A record succeeds when both acceptances occur and the selected bonds meet `relation`: `"same"` for the same actual bond, `"different"` for distinct bonds, or `"any"`.

For `observable="winding_record"` return the limiting N→∞ probability of record success given the total band and the prescribed winding test with `normalization="conditional"`. With `"joint"` return the probability including those restrictions before taking the limit.

The winding_record input keys are `observable`, `scale`, `total_band`, `settings`, `winding_shift`, `relation`, and `normalization`. Scale is in [.48,1.43], temperatures in [.39,1.45], fluxes and phases in [−3.14,3.14], and coefficients in [−3.53,3.53]. Total band endpoints are in [.28,26.7] with width at least .56. A nonnull winding shift is an integer from −3 through 3.

For `observable="reference_variance"` use only `temperature` in [.26,1.56]. Return the thermal angle variance of an unrestricted isolated harmonic bond of compliance gain at that temperature. Gain is in [.69,1.31]. `Model.fit(records)` receives `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
