# Triple-latched branch recapture

A frozen three-level catalogue has families, branches within families, and sites within branches. At depth \(j=0,1,2\), a node at the preceding depth has \(\lfloor e^{N\texttt{ratios}[j]\texttt{variances}[j]}\rfloor\) children. Each child has an independent centered Gaussian energy increment of variance \(Ng^2\texttt{variances}[j]\). Use the resulting Gibbs law at inverse temperature `beta`, with each site's energy summed along its path.

Three independent Gibbs clicks are taken from the same shot. Keep a shot if the first two clicks select the same actual site, and the third selects a site in a different actual branch of the same family. For the kept shot the seven later sampling classes have this exact order.

1. The first tagged site.
2. Other sites in its branch.
3. The third click's tagged site.
4. Other sites in that tag's branch.
5. All other branches of the selected family.
6. All other families.
7. One fixed reference site in its own branch and family.

Two further slots draw independently within the kept shot. Each catalogue site's weight is its original Gibbs probability times the coefficient of its class from the corresponding row of `weights`. The reference gets the last coefficient of the row as its site weight. The `reads` entries are zero-based classes 0 through 6 or −1 to accept any.

Require `relation` of the two later draws, using exactly `"site"` for one actual site, `"branch"` for one actual branch, `"family"` for one actual family, `"different_branches"` for two distinct branches, or `"any"`. Let \(B_0,B_1\) be the original total Gibbs masses of the two tagged branches in click order. A non-null `probe` is an array \([c,s]\) giving the center and width. It multiplies the flag by \(\exp[-(B_0-B_1-c)^2/(2s^2)]\). A null probe leaves the flag unchanged.

For `observable="branch_record"` return the limiting conditional mean of the flag and probe among kept shots as \(N\to\infty\). All fields are top level. The three ratios lie in [.11,.19], [.24,.35], and [.42,.56]. Variances lie in [.51,1.26] and beta in [1.84,2.65]. The two weight rows contain seven entries each in [.27,1.76]. Probe centers are in [−.82,.85] and widths in [.16,.59].

For `observable="warm_energy"` use only the three `variances` and beta in [.085,.319] for an unrestricted catalogue at ratios [.16,.29,.49]. Return the limiting mean Gibbs energy per \(N\). The shared gain is in [.68,1.42]. Implement `Model.fit(records)` to store `self.gain` and return the model. Implement `Model.predict(experiments)` with one scalar per input in order.
