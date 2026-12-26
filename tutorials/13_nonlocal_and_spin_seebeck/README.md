# 13 · Nonlocal transport and the spin Seebeck effect

**Goal:** turn the bulk magnon coefficients of a magnet into the two classic Pt-contact signals: the nonlocal
voltage between two strips and the longitudinal spin Seebeck effect (LSSE).

**Physics.** Magnons carry spin; their chemical potential μ diffuses through the film and relaxes over λ_m. A Pt
strip injects μ by the spin Hall effect, and a second strip at distance d detects it, so the signal decays as
e^{−d/λ_m}. In the LSSE a temperature gradient across the film drives a magnon spin current (coefficient L) into
the Pt on top. It grows as d² for thin films and saturates once d ≫ λ_m.

**Publication:** L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine, B. J. van Wees, Phys. Rev. B
**94**, 014412 (2016), Eqs. 30–32 and Table II; fit function of L. J. Cornelissen *et al.*, Nat. Phys. **11**,
1022 (2015).

## Run

```bash
qkt run tutorials/13_nonlocal_and_spin_seebeck/input.toml -o results/tutorial_13      # about 2 s
python tutorials/13_nonlocal_and_spin_seebeck/check.py
```

Output: `experiment_1_nonlocal.json` (`d_m`, `R_1w` and `R_2w` per unit strip length, `sigma_m`) and
`experiment_<n>_spin_seebeck.json` (`T`, `sigma_m`, `L`, `lambda_m`, `g_s`, `sigma_sse` in V/K, `V`).

## What to look at

* The magnet is a YIG stand-in: square ferromagnetic layers with the YIG spin-wave stiffness. The engine computes
  σ_m and L from the bands with `tau = "0.1 ps"`. Here σ_m = 9.9×10⁵ S/m and L = 3.7×10³ A/m; Table I of the
  paper gives 5×10⁵ S/m and 1.6×10⁴ A/m for 3D YIG. λ_m = 9.4 µm and the Pt values of Table II are inputs.
* `pt = {...}`: geometry and interface conductance g_s of the strips. The other Pt constants are those of Table II
  (σ_e = 2×10⁶ S/m, λ_s = 1.5 nm, θ = 0.11).
* `distances_um` are centre-to-centre distances. The film is 210 nm thick and the strips are 300 nm × 7 nm
  (geometry B of the paper).
* Several `[[experiment]]` tables of the same type are allowed; here three film thicknesses for the LSSE.

## Comparison with the publication (`check.py`)

| quantity | Qinetic | publication |
|---|---|---|
| nonlocal: decay length from the Nat. Phys. fit | 9.53 µm | λ_m = 9.4 µm |
| σ_SSE, film 0.25 / 0.5 / 200 µm | 0.0359 / 0.1434 / 100.42 nV/K | tanh(t/2λ_s) × Eq. 30, equal to 1e-6 |
| σ_SSE(0.5 µm)/σ_SSE(0.25 µm) | 3.995 | 4 (∝ d², d ≪ λ_m) |
| saturation | 100.4 nV/K | Eq. 32: 101.5 nV/K (transparent limit, 1 % off because g_s λ_m/σ_m ≈ 90) |

The factor tanh(t/2λ_s) is the finite Pt thickness, which Eq. 30 leaves out (t ≫ λ_s). The paper's 9.6 and 7.7 µV
injector accumulations, the SMR estimate and the closed 1D limits are checked in
`benchmarks/cornelissen2016_nonlocal_pt` (Python interface).

## Try next

* `T = [50.0, 100.0, 200.0, 300.0]` in an LSSE table: σ_SSE(T) from the engine's L(T) and σ_m(T).
* Flip the magnet (`spins = [-1]`, `Bz = -0.0862`): the LSSE changes sign (odd in M).
* `R_2w` is the thermally driven (second-harmonic) nonlocal signal, a prediction not compared with the paper.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_13_bands.png)

**`experiment_1_nonlocal.png`**: virtual experiment 1 (nonlocal)

![virtual experiment 1 (nonlocal)](../../docs/images/tutorial_13_experiment_1_nonlocal.png)

**`experiment_2_spin_seebeck.png`**: virtual experiment 2 (spin seebeck)

![virtual experiment 2 (spin seebeck)](../../docs/images/tutorial_13_experiment_2_spin_seebeck.png)

**`experiment_3_spin_seebeck.png`**: virtual experiment 3 (spin seebeck)

![virtual experiment 3 (spin seebeck)](../../docs/images/tutorial_13_experiment_3_spin_seebeck.png)

**`experiment_4_spin_seebeck.png`**: virtual experiment 4 (spin seebeck)

![virtual experiment 4 (spin seebeck)](../../docs/images/tutorial_13_experiment_4_spin_seebeck.png)
<!-- /figures -->
