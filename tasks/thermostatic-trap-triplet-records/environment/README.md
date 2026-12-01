# Thermostatic trap triplet records

Three independent Poisson clouds of positive trap loads \(J\) have intensity densities proportional to \(J^{-3/2}dJ\). The coefficients for common, strong private and weak private are \(g\,\texttt{scales}[0]/2\), \(\varepsilon g\,\texttt{scales}[1]/2\) and \(\varepsilon^2g\,\texttt{scales}[2]/2\). Their actual totals are \(C,A,B\), respectively.

Independently draw a thermostat offset \(U\) uniformly in `thermostat`. Set \(L=\log(1/\varepsilon)\), \(a=g\,\texttt{scales}[1]\sqrt{\pi}/2\), and
\[
 D=\frac{a^2}{L+(\texttt{log_tick}/2)\log L+\texttt{trim}+U}.
\]
Condition on \(A+C-\varepsilon^2 D= \texttt{total}\) and \(B+C=\texttt{total}\) using their joint density. The thermostat offset in the retained sample is latent until the shot is prepared.

There are three readout slots in fixed order. The first uses the strong port (clouds \(C,A\)). The last two each use the weak port (clouds \(C,B\)) of that same shot. All three slots have the same physical common traps and the same single physical reference trap. Each slot has its own `common`, `private` and `reference` weights. Common trap \(J\) gets weight \(\texttt{common}\,J\), and the one reference trap gets weight `reference`. A private trap of load \(J\) gets weight \(\texttt{private}\,J L^{\texttt{boost}}/\varepsilon^2\) in the first slot, and \(\texttt{private}\,J/\varepsilon^{\texttt{weak_power}}\) in the last two. Given the actual clouds, draw independently by weight in each slot. A slot's `read` is `"common"`, `"private"`, `"reference"` or `"any"`.

The flag requires all slot reads, the `partition` of actual picked traps, and the optional thermostat and weak-load marks. The partition is `"all_same"`, `"one_pair"` (exactly two picks agree), `"all_different"` or `"any"`. A nonnull `thermostat_band` requires the actual \(U\) in its inclusive interval. `weak_mark` is 0 for \(B<\varepsilon^3\), 1 for \(B\ge\varepsilon^3\) and −1 for either. For `observable="trap_record"` report the conditional flag probability in the limit \(\varepsilon\downarrow0\).

The saved inputs are those named above. `scales` contains three values in [.36,1.54], `total` is in [.56,3.43], `trim` is in [−1.29,1.29], `log_tick` is an integer in [1,5], `boost` is 0 or 1, and `weak_power` is 2 or 4. `thermostat` endpoints increase in [−.92,1.17] with width at least .24, and a non-null `thermostat_band` is an increasing interval in [−1.1,1.32]. `slots` contains the three readout dictionaries in the stated strong, weak, weak order, with all weights in [.28,1.65]. For `observable="reference_resistance"` use only `drive` in [.26,1.71] and return \(g\,\texttt{drive}\). The gain \(g\) is in [.68,1.32].

Implement `Model.fit(records)` to set `self.gain` and return the model. Implement `Model.predict(experiments)` to return a one-dimensional sequence in input order.
