# Cubic conversion aperture records

On each shot the source picks bank \(j\) with probabilities proportional to \(\texttt{weight}\,\epsilon^{\texttt{prior_tick}/4}\). In that bank the complex incident amplitude \(z\) has independent real and imaginary parts, Gaussian with means `means` and standard deviations `widths` in that order. Put \(w=g z/\epsilon^{1/4}\), and let
\[
P(w)=w^3-3\texttt{shape}^2 w .
\]
The instrument keeps the shot when the output amplitude \(\epsilon^{3/4}P(w)\) lies in the complex disk of radius \(\texttt{radius}\,\epsilon^{(3+\texttt{aperture_tick})/4}\) and center \(\epsilon^{3/4}C_\epsilon\).

The bank field `mode` is `"regular"` or `"fold"`. Interpret the two entries of `offset` as the real and imaginary parts of \(D\). For regular mode \(C_\epsilon=D\). For fold mode put \(w_*=\texttt{sign}\,\texttt{shape}\) and use \(C_\epsilon=P(w_*)+D\,\epsilon^{\texttt{offset_tick}/4}\).

Among kept shots require bank `read_bank` (0, 1, or −1 for either). If `probe` is not null it is an array \([m_0,m_1,s]\) and multiplies the record by \(\exp[-|u-(m_0+i m_1)|^2/(2s^2)]\). In regular mode \(u=w/g\). In fold mode \(u=(w-w_*)/[g\,\epsilon^{\min(\texttt{offset_tick},\,\texttt{aperture_tick})/8}]\). For `observable="aperture_record"` return the limiting conditional mean of this record given that the shot was kept as \(\epsilon\downarrow0\). The probe uses the actual gain.

There are two dictionaries in `banks`, each with exactly `weight`, `prior_tick`, `means`, `widths`, `shape`, `radius`, `mode`, `sign`, `offset`, `aperture_tick` and `offset_tick`. Weight, shape, radius and widths are in [.38,1.45] and means in [−1.29,1.29]. The named ticks are integers, prior tick in 0 through 12 and both other ticks in 1 through 6. The `sign` is ±1 and is ignored for regular mode, as is offset tick. A regular offset has imaginary magnitude at least .25. All offset components have magnitude at most 1.43 and a fold offset has complex magnitude at least .28. All remaining fields are top level. Probe centers are in [−1.68,1.68] and width in [.18,.65].

For `observable="reference_force"` use only `drive` in [.24,1.63]. Return \(g\,\texttt{drive}\), with \(g\in[.68,1.42]\). Implement `Model.fit(records)` to store `self.gain` and return the model. Implement `Model.predict(experiments)` with one scalar per input in order.
