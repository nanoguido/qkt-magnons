# 16 · THz photodetection of a magnon spin current

**Goal:** follow a light-driven magnon spin current all the way to a voltage: the DC spin photocurrent of the
magnet, its injection into a Pt side contact and the inverse spin Hall voltage.

**Physics.** The electric field of light couples to moving magnetic moments through the Aharonov–Casher phase. In a
magnet without inversion symmetry this drives a DC magnon spin current, quadratic in the field. At a side contact
the current crosses the interface, reduced by spin back-flow from the Pt, and the inverse spin Hall effect turns it
into a voltage along the strip.

**Publication:** detector: P. Vaidya *et al.*, Science **368**, 160 (2020), Eq. (4) and its Pt parameters
(d_N = 4 nm, θ = 0.08, λ = 1.4 nm, σ = 4×10⁶ S/m, g_r = 2.86×10¹⁸ m⁻²). Magnet: the breathing kagome ferromagnet of
Y. Wang, Z.-G. Zhu, G. Su, arXiv:2307.10882 (2024).

## Run

```bash
qkt run tutorials/16_thz_photodetection/input.toml -o results/tutorial_16      # about 2 s
python tutorials/16_thz_photodetection/check.py
```

Output: `experiment_<n>_photodetector.json` with `omega`, `J_code` (engine current per unit amplitude) and
`V_ISHE` (V), and a figure of |V| against frequency.

## What to look at

* `omega` is the photon energy in the energy unit (meV here): 0.15 meV = 36 GHz, 1 meV = 242 GHz.
* `coupling = "ac"` (default) is the Aharonov–Casher phase. `"dipole"` (with `dipole` in C m) is a magnetoelectric
  vertex, for example exchange striction.
* The voltage is of order 1e-19 V at 1 MV/m. The Aharonov–Casher vertex is ~1e-6 of a Zeeman vertex
  (relativistically small), so this current cannot be measured. The same chain with a dipole vertex gives
  measurable numbers (`examples/experiments/photocurrent_detection.py`).
* The detector is fixed by the set-up: the Pt above, a side contact, an illuminated length of 20 µm, and a
  magnon σ_m = 3.7×10⁵ S/m and λ_m = 9.4 µm. Only `pt_length_mm` is an input.

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Eq. (4) |
|---|---|---|
| V(2E₀)/V(E₀) | 4 | 4 (V ∝ B⊥², i.e. ∝ field²) |
| V(2L)/V(L) | 2 | 2 (V ∝ L) |
| V/J over three photon energies | constant to 4e-16 | linear detector |
| V at 0.15 meV | −2.28643e-19 V | −2.28643e-19 V (back-flow and ISHE factors of Eq. 4) |

**Back-flow convention.** Eq. (4) uses r_N = 2λ coth(d_N/2λ)/σ, so G_s r_N = 0.087 for these numbers. Tserkovnyak's
form with coth(d_N/λ) gives 0.078. The package follows Eq. (4). In this set-up the magnon side limits the injection
(σ_m/λ_m ≈ 4×10¹⁰ S/m² ≪ G_eff ≈ 10¹⁴ S/m²), so the two conventions change V by only 3e-6. The spin-pumping
measurement itself (25 nV, g_r from Eq. 4, and the lead distance L ≈ 0.1 mm that it implies) is checked in
`benchmarks/vaidya2020_subthz_spin_pumping_pt` with the Python interface.

## Try next

* `pol_angle = 90.0`: the voltage changes sign (the trigonal response has no polarization-independent part).
* `omega = { start = 0.1, stop = 7.0, num = 30 }`: resonances at the magnon band edges.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_16_bands.png)

**`experiment_1_photodetector.png`**: virtual experiment 1 (photodetector)

![virtual experiment 1 (photodetector)](../../docs/images/tutorial_16_experiment_1_photodetector.png)

**`experiment_2_photodetector.png`**: virtual experiment 2 (photodetector)

![virtual experiment 2 (photodetector)](../../docs/images/tutorial_16_experiment_2_photodetector.png)

**`experiment_3_photodetector.png`**: virtual experiment 3 (photodetector)

![virtual experiment 3 (photodetector)](../../docs/images/tutorial_16_experiment_3_photodetector.png)
<!-- /figures -->
