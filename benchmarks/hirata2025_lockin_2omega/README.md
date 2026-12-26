# Virtual 2ω experiment: two-heater lock-in protocol (Hirata et al. 2025) on a Hall bar of a magnon antiferromagnet

Set-up 1 of `docs/experiments_roadmap.md`, module `qinetic.experiments.lockin_2omega`.

**References** (`bib.txt`).
- Y. Hirata, T. Kikkawa, H. Arisawa and E. Saitoh, *Nonlinear Seebeck effect in Ni81Fe19|Pt at room
  temperature*, arXiv:2507.03249 (2025): two heaters on either side of the sample, each driven by a biased AC voltage
  V_i(t) = V_i0 + V_i,amp sin(ωt + φ_i), φ_1 = 0, φ_2 = φ; the 2ω signal after subtracting the run with only the
  V_amp terms scales as (ΔT)² (their Fig. 3b) and as sin²(φ/2) cos φ with the heater phase (text). Their
  normalised signal Ṽ_2ω/(V_1ω)² scales as 1/l (Fig. 4d).
- Y.-L. Wu and X.-Q. Yu, arXiv:2601.17252 (2026): proposal of the 2ω lock-in detection of a nonlinear Nernst effect
  with a heater at ω/2 (the `modulated` drive here); open-circuit Hall-bar signal = W j^(2ω)/σ, the analogue of the
  W/l² law below.
- Y. Onose *et al.*, Science **329**, 297 (2010): the linear thermal Hall bar, ΔT_⊥/ΔT_∥ = (W/l) κ_xy/κ_yy.

**What is reproduced.** Hirata et al. measure a voltage in a metal; here the signal is the temperature of a magnon
antiferromagnet. The case reproduces the protocol laws, which depend only on the drive, the lock-in and the
quadratic response, and then predicts the magnitude for a magnon magnet with the engine's coefficients:

| law | paper | here |
|---|---|---|
| quadratic in the gradient | Ṽ_2ω ∝ (ΔT)² (Fig. 3b) | ΔT_⊥(2ω) ∝ ΔT_∥(ω)², slope 2 to 1e-3 |
| heater phase | Ṽ_2ω ∝ sin²(φ/2) cos φ | in-phase part −sin²(φ/2) cos φ, quadrature −sin²(φ/2) sin φ, to 1e-3 (exact in the uniform-gradient region) |
| length | Ṽ_2ω/(V_1ω)² ∝ 1/l (longitudinal, open circuit) | transverse: ΔT_⊥(2ω)/ΔT_∥(ω)² ∝ W/l² (Hall bar). The longitudinal thermal analogue is *not* local: see below |
| subtraction | run with V_i0 = 0 subtracted | the same (`protocol()`: 'full' minus 'amp') |
| linear Hall bar | (Onose) ΔT_⊥/ΔT_∥ = (W/l) κ_xy/κ_yy | to 1e-4, honeycomb AFM in a field (PT broken) |

**Conventions**

| quantity | paper | here |
|---|---|---|
| drive | V_i(t) = V_i0 + V_i,amp sin(ωt + φ_i) | `biased_ac_heater(V0, Va, R, phase)`; powers Re Σ P_m e^{imωt} |
| harmonics | lock-in at 2ω of the heater voltage | complex amplitudes (peak) referred to the heater waveform; rms = |X|/√2 |
| gradient | ∇T ∝ r1 V1² − r2 V2² (their Eq. 4) | full 2D heat equation of the flake with both heaters, clamped at both ends |
| second-order law | V = S_2 (ΔT)²/l | j_c = −Σ_n τⁿ κ^(n)_{c;ab} ∂_aT ∂_bT (engine), sheet K2 = t Σ τⁿ κ^(n) |
| sign of the 2ω signal | not compared (sign of S_2) | normalised to the value at φ = π |
| sample | NiFe(5 nm)/Pt(5 nm), w = 5 µm, l = 20, 40, 60 µm, heaters 10 µm away, 6.723 Hz | magnon flake 20 nm, W = 5 µm, l = 20, 40, 60 µm, heaters 5 µm wide 10 µm from the segment, clamps 5 µm beyond, 6.723 Hz |

**Magnet and parameters** (`model.toml`, `run.py`): MnPS3-like Néel honeycomb antiferromagnet with the parameters of
Cheng, Okamoto and Xiao (as in `benchmarks/cheng2016_spin_nernst`, D2 = 0.21 meV), energy unit 1 meV, Mn–Mn distance
3.5 Å, layer spacing 6.5 Å, magnon τ = 5 ps, phonon background κ_ph = 1 W/m/K, heat capacity 1.5×10⁵ J/m³/K. PT and C3:
κ_xy = 0 and K2 is a pure trefoil, K2'_{y;xx}(θ) ∝ sin 3θ for this orientation of the DMI. The bar is cut at θ = 30°
from the crystal x axis (maximum of the transverse signal; at θ = 0 the transverse trefoil vanishes and the
longitudinal one is largest).

**Approximations.** Thin plate (temperature uniform through the thickness); coefficients static (ωτ ≪ 1); second
order in the heating power; the background non-linearity from dK/dT is available (`dT_rel`) but off here. The heat
capacity is kept in the dynamic check: ω L²c/K ≈ 0.02 at 6.723 Hz, so the quasi-static result holds to < 1 %.

**Findings beyond the laws.**
1. Nonlocal heater contribution: next to the heaters the gradients are large and two-dimensional; their second-order
   current has a transverse dipole that decays along the bar as exp(−π d/W). With the segment 10 µm (2W) away it is
   ~3 % of the signal at θ = 30° and is all that remains at θ = 0° (where the local transverse coefficient vanishes).
2. The phase law is exact only where the ω gradient is uniform (∝ P_1 − P_2). In a bar with a substrate drain
   instead of clamps the gradient of each heater varies along the bar and the law fails by (W/l)² (0.5 % at l = 20W;
   `tests/test_experiments_2omega_edge.py::test_two_heater_phase_law`).
3. The longitudinal 2ω temperature difference of a closed heat circuit is not local: with T fixed at both clamps,
   K ∂_xT2 = j2_x(x) − ⟨j2_x⟩ (the average over the whole bar, dominated by the heater regions), so it does not
   follow the 1/l law of the open-circuit voltage of Hirata et al. It is kept as a diagnostic (`len_par2w_angle0`).
4. Size: for ΔT_∥(ω) = 1 K over l = 40 µm at 30 K, ΔT_⊥(2ω) ≈ 0.1 µK (quick grid; converged value in
   `results/report.json`). The phonon background sets the denominator: ΔT_⊥ ∝ K2/K.

**Running.** `python3 benchmarks/hirata2025_lockin_2omega/run.py` (engine at N = 150 for five temperatures and about
200 finite-element solutions; minutes), then `compare.py`. Quick checks: `pytest
benchmarks/hirata2025_lockin_2omega/quick_test.py` (about 15 s; every check of `compare.py` on a coarse run).

**Open.** Absolute numbers depend on τ, κ_ph and the thickness, which are inputs. The MnPS3 model in a field gives
an anisotropic symmetric K at low T on coarse grids (not used here: the linear Hall check uses
`examples/afm_honeycomb.toml` at Bz = 0.2).
