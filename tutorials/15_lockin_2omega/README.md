# 15 · Lock-in detection of a nonlinear thermal response (2ω)

**Goal:** simulate the lock-in experiment that isolates a second-order thermal response: heat a Hall bar at
frequency ω and read the transverse temperature difference at 2ω.

**Physics.** A PT-symmetric antiferromagnet has no linear thermal Hall effect, but its second-order heat current
K2 ∂T∂T can be transverse. Heating at ω makes a gradient at ω, so its square appears at 2ω, where a lock-in
separates it from the much larger linear signal. In a C3 crystal K2 is a pure trefoil: the transverse signal goes
as sin 3θ with the angle θ of the bar.

**Publication:** Y. Hirata, T. Kikkawa, H. Arisawa, E. Saitoh, arXiv:2507.03249 (2025): the 2ω signal scales as
(ΔT)² (Fig. 3b) and the normalised signal as 1/l (Fig. 4d). Magnet: monolayer MnPS3 with the parameters of Cheng,
Okamoto, Xiao, PRL **117**, 217202 (2016).

## Run

```bash
qkt run tutorials/15_lockin_2omega/input.toml -o results/tutorial_15      # about 2 s
python tutorials/15_lockin_2omega/check.py
```

Output: `experiment_<n>_lockin.json` with `angles`, `dT_perp_2w` and `dT_par_w` (K, lock-in amplitudes; the
quadrature parts are in `*_imag`) and a figure of ΔT_⊥(2ω) vs angle.

## What to look at

* The heater is a strip at one end of the bar, driven by an AC current `current_uA` with no DC bias. `frequency_Hz`
  is the frequency of the heating power. `ΔT_∥(ω)` is read between 0.3 l and 0.7 l, `ΔT_⊥(2ω)` across the bar at
  its centre.
* The heat equation is solved on the bar with the heat capacity, so a phase lag (the `_imag` parts) appears. It
  grows with the length of the bar.
* `kappa_phonon` (W/m/K) is the phonon background: it carries most of the heat and sets the size of ΔT_∥.
* `N = 40` is a coarse k grid. It sets the magnitude of K2, not the laws below.

## Comparison with the publication (`check.py`)

| law | Qinetic | publication |
|---|---|---|
| \|ΔT_⊥(2ω)\| vs \|ΔT_∥(ω)\|, 10/20/40 µA | exponent 2.000000 | (ΔT)², Fig. 3b |
| ΔT_⊥(2ω)/ΔT_∥(ω)² at l = 400 vs 200 µm | 0.25006 | (200/400)²: W/l², the Hall-bar analogue of the 1/l law of Fig. 4d |
| ΔT_⊥(2ω) vs bar angle (0–120°) | A sin 3θ, residual 6e-7 | C3 trefoil, zero at 0° and 60° |

The 1/l law of the paper is for an open-circuit longitudinal voltage. Its thermal analogue in a closed heat
circuit is not local, so the transverse W/l² law is used here (`benchmarks/hirata2025_lockin_2omega/README.md`).
The heater-phase law sin²(φ/2) cos φ of the paper needs two biased heaters. That is not an input of
`[[experiment]] lockin` (one unbiased heater); the benchmark checks it with the Python interface.

## Try next

* `T = 10.0` or `50.0`: the size of the signal; `kappa_phonon = 0.1`: a smaller background gives a larger ΔT_⊥.
* `frequency_Hz = 1000.0`: the bar no longer follows the heater (quasi-static regime lost), and the quadrature
  part grows.
* `N = 90`: the converged K2 (slower); the laws above do not change.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_15_bands.png)

**`experiment_1_lockin.png`**: virtual experiment 1 (lockin)

![virtual experiment 1 (lockin)](../../docs/images/tutorial_15_experiment_1_lockin.png)

**`experiment_2_lockin.png`**: virtual experiment 2 (lockin)

![virtual experiment 2 (lockin)](../../docs/images/tutorial_15_experiment_2_lockin.png)

**`experiment_3_lockin.png`**: virtual experiment 3 (lockin)

![virtual experiment 3 (lockin)](../../docs/images/tutorial_15_experiment_3_lockin.png)

**`experiment_4_lockin.png`**: virtual experiment 4 (lockin)

![virtual experiment 4 (lockin)](../../docs/images/tutorial_15_experiment_4_lockin.png)
<!-- /figures -->
