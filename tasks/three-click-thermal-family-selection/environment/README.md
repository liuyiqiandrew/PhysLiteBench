# Three-click thermal family selection

A Gaussian catalogue has \(\lfloor e^{N\,\texttt{ratios}[0]\,\texttt{variances}[0]}\rfloor\) families and \(\lfloor e^{N\,\texttt{ratios}[1]\,\texttt{variances}[1]}\rfloor\) sites per family. Each family has an independent centered Gaussian energy of variance \(Ng^2\texttt{variances}[0]\). Each site has an independent centered Gaussian offset of variance \(Ng^2\texttt{variances}[1]\), added to its family energy. Use the original Gibbs probabilities over labelled sites at inverse temperature `beta`.

Three initial clicks select independent sites from the original frozen Gibbs sample. Keep the shot if the first two clicks hit the same actual site, and the third click hits a site in a different family. Call the first tagged family's mass \(F_A\) and the third click's tagged family's mass \(F_B\), both in the original normalized Gibbs law.

Each of two later slots draws a site independently on that same kept shot. Its row of `weights` has six entries in this order: first tagged site, other sites in its family, third tagged site, other sites in its family, all untagged families, and one fixed reference site in its own family. A catalogue site's weight is the class coefficient times its original Gibbs probability. The fixed reference gets its coefficient as a single site weight. `reads` gives the two required classes (0–5 or −1 for any).

The later draws' `relation` is one of the literal values `"site"` for the same physical site, `"family"` for the same actual family, `"different_families"`, or `"any"`. A non-null `probe` multiplies this record by \(\exp[-(F_A-F_B-\texttt{probe}[0])^2/(2\,\texttt{probe}[1]^2)]\). For `observable="three_click_record"` return the limiting mean of the later record and probe conditional on the three-click keep rule, as \(N\to\infty\).

All fields are top level. Ratios are respectively in [.14,.25] and [.32,.52], variances in [.51,1.24], and beta in [1.82,2.62]. There are two rows of six weights in [.28,1.76], and two reads. The probe center is in [−.82,.86] and its width in [.15,.58].

For `observable="warm_energy"` use only `variances` and `beta` in [.086,.323] for a separate unrestricted catalogue with fixed ratios [.19,.38]. Return the limiting mean Gibbs energy per \(N\) with shared gain in [.68,1.42]. Implement `Model.fit(records)` to store `self.gain` and return the model. Implement `Model.predict(experiments)` with one scalar per experiment in input order.

