# Transverse force cancellation

Each of three actuator banks has N actual elements. A bank j element has positive strength (gain*scales[j]/N)² Y with independent Y and P(Y>y)=y^(−1/2) for y≥1. Write S_j for the bank totals. In fixed Cartesian units the apparatus reads two net forces at overload R>1.

```
F_x = S_0-S_1
F_y = tilt * R^(-tilt_power/4) * S_1 - S_2
```

The shot is kept if S_1>R, abs(F_x)<widths[0], and abs(F_y)<widths[1]. Let p=tilt_power/4 and define q=max(0,1−p) if tilt is nonzero, or q=0 otherwise.

Each entry in `settings` makes a separate weight-proportional read of the same frozen sample. The weight of an actual bank j element is its strength times multipliers[j]*R^(−ticks[j]/4). Include the fixed reference element with weight `background`; it is the same element in both settings. A setting's read is `"bank0"`, `"bank1"`, `"bank2"`, `"reference"` or `"any"`. Conditional on the frozen sample the draws are independent. The relation is `"same"` for one actual element in both reads, `"different"` for distinct elements, or `"any"`.

If `level_band` is nonnull additionally require S_1/R in its inclusive interval. If `transverse_band` is nonnull require S_2/R^q in that interval. `vertical_sign` is −1 or 1 to require that strict sign of F_y, or 0 for either. Both reads, the relation and these three requirements define record success. These additional rules do not affect the base gate.

For `observable="force_record"` and `normalization="conditional"` return the limiting record probability given just the base gate. Take N→∞ at fixed R, then R→∞. With `"coefficient"` instead multiply the joint probability of record and base gate by R^(2+3*q/2) before taking R→∞.

The force_record keys are `observable`, `scales`, `widths`, `tilt`, `tilt_power`, `settings`, `relation`, `level_band`, `transverse_band`, `vertical_sign`, and `normalization`. Scales, multipliers and ticks have three entries. Scale values are in [.49,1.42], the two widths in [.32,1.23], tilt is in [.32,1.55] or is zero, and tilt_power is an integer from 0 through 7. Multipliers are in [.36,1.51], ticks are integers from 0 through 7, and backgrounds in [.29,1.45]. Level band endpoints are in [1,9.5] with width at least .32. Transverse band endpoints are in [0,8.3] with width at least .24.

For `observable="reference_force"` use only `drive` in [.26,1.71]. The force of a separate reference actuator is gain*drive. Return that force. Gain lies in [.69,1.31]. `Model.fit(records)` takes `input`, `value` and positive `sigma`, sets self.gain and returns self. `Model.predict(experiments)` returns a one-dimensional NumPy array in input order including empty input.
