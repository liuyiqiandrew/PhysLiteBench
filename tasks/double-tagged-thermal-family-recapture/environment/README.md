# Double-tagged thermal family recapture

A frozen Gaussian catalogue has \(\lfloor\exp(N\,\texttt{ratios}[0]\,\texttt{variances}[0])\rfloor\) families. Each has \(\lfloor\exp(N\,\texttt{ratios}[1]\,\texttt{variances}[1])\rfloor\) sites. Every family has an independent centered Gaussian energy of variance \(Ng^2\texttt{variances}[0]\). Each site has its own independent centered Gaussian energy of variance \(Ng^2\texttt{variances}[1]\), added to its family energy. Use the original Gibbs distribution over all labelled sites at inverse temperature `beta`.

Draw two original sites independently given the frozen catalogue. Keep the shot if they belong to the same actual family. They may be the same site. The two original draws are ordered. The following five classes are used in later draws.

- Class 0 is the first original site.
- Class 1 is the second original site if it is distinct, otherwise this class is empty.
- Class 2 is the rest of the chosen family.
- Class 3 is every site in another family.
- Class 4 is one fixed reference site with its own separate family.

Two later slots draw independently from the same catalogue and reference. A catalogue site's weight is its **original normalized Gibbs probability** times its class coefficient from the slot's row of `weights`. The reference's weight is that row's class-4 coefficient. Each slot chooses proportionally to these weights. The `reads` entries are classes 0–4 or −1 for any.

The flag requires `initial_read` on the original sites (`"same"`, `"different"` or `"any"`). It also requires `relation` of the two **later** draws. The literal values are `"site"` for one shared physical site, `"family"` for the same actual family, `"different_families"`, and `"any"`. When `probe` is non-null, multiply the record by \(\exp[-(S-\texttt{probe}[0])^2/(2\,\texttt{probe}[1]^2)]\), where \(S\) is the total original Gibbs probability of the distinct latched sites, counting each actual site once. For `observable="family_record"` return the limiting conditional mean of the flag and probe given the original same-family requirement as \(N\to\infty\).

All fields are top level. Ratios are respectively in [.13,.25] and [.32,.51], variances in [.49,1.26], beta in [1.81,2.65], and there are two weight rows with five entries in [.28,1.79]. The two entries of `probe` are a center in [.06,.94] and a width in [.15,.61].

For `observable="warm_energy"` use only the two `variances` and `beta` in [.085,.319] for an unrestricted catalogue at fixed ratios [.18,.38]. Return its limiting mean Gibbs energy per \(N\). Gain is in [.68,1.42]. Implement `Model.fit(records)` to store `self.gain` and return the model. Implement `Model.predict(experiments)` with one scalar per experiment in input order.

