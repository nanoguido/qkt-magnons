# 03 · Spin Nernst effect

**Goal:** compute the magnon spin Nernst coefficient α^s_xy(T) of an antiferromagnet and compare it with a closed
formula.

**Physics.** In a Néel antiferromagnet the two magnon species carry opposite spin (±ħ). A DMI gives them opposite
Berry curvature, so a temperature gradient pushes them to opposite sides: no heat Hall current, but a transverse
**spin** current. The net Chern number is zero; what `qkt check` prints as `chern: +0, +0` is expected.

**Publication:** V. A. Zyuzin and A. A. Kovalev, PRL **117**, 217203 (2016), Eq. (10) (model) and Eq. (15)
(α^s_xy), D = 0.1 J.

## Run

```bash
qkt check tutorials/03_spin_nernst/input.toml
qkt run tutorials/03_spin_nernst/input.toml -o results/tutorial_03      # about 3 s
python tutorials/03_spin_nernst/check.py
```

## What to look at

* `spins = [1, -1]`: the Néel order. `observables = ["spin"]`: the current of S^z (set by `spin_axis` in `[model]`).
* `linear_hall` of `bulk_spin_gradient.csv` is α^s_xy **per unit cell**; divided by the cell area, 3√3/2, it is the
  dimensionless coefficient of the paper (units of k_B), with J_s = −α^s ∇T.
* **Factor 2.** Qinetic gives exactly half of Eq. (15): that equation sums both blocks of the 4×4 Nambu Hamiltonian,
  which hold the same magnons twice. Counting each magnon once (as Cheng, Okamoto and Xiao, PRL 117, 217202) gives
  Qinetic's value. Details in `benchmarks/zyuzin2016_spin_nernst/README.md`.
* The model is gapless (Goldstone mode at Γ). `qkt` notes it and shifts the k grid by half a step, so that k = 0,
  where the Bose occupation diverges, is not sampled.

## Comparison with the publication (`check.py`)

| T (units of JS) | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| α^s_xy, Qinetic | −1.1820e-5 | −7.5892e-4 | −2.9093e-3 | −4.4330e-3 |
| Eq. (15) / 2 | −1.1823e-5 | −7.5894e-4 | −2.9093e-3 | −4.4331e-3 |

Tolerance 1e-3 (relative). `check.py` also verifies α^s_xx = 0: the two species have the bands E(k) and E(−k)
(Eq. 13) and their longitudinal spin currents cancel. The T⁴ law at low T (Eq. 17) needs much finer k grids: see the
benchmark.

## Try next

* `D = 0.2`: α^s_xy doubles at low T (Eq. 17 is linear in D).
* Add `"heat"` to `observables`: κ_xy is zero to machine precision (the two Hall currents of heat cancel).
* MnPS3: `benchmarks/cheng2016_spin_nernst/model.toml` (meV, S = 5/2, J1-J2-J3, D2, easy axis) with
  `[units] energy_meV = 1.0` and `temperatures = {start = "5 K", stop = "80 K", num = 16}`, `N = 300`: α^s_xy changes
  sign with temperature, as in Fig. 3 of Cheng, Okamoto and Xiao.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_03_bands.png)

**`bulk_spin.png`**: spin-current coefficients vs temperature (qkt run, [bulk])

![spin-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_03_bulk_spin.png)
<!-- /figures -->
