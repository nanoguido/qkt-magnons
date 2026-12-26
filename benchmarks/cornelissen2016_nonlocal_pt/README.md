# Cornelissen et al. (2016): nonlocal magnon spin transport in YIG|Pt by magnon chemical-potential diffusion

L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, *Magnon spin transport driven by
the magnon chemical potential in a magnetic insulator*, PRB **94**, 014412 (2016), arXiv:1604.03706 (CPBDW).
Fit function: L. J. Cornelissen *et al.*, Nat. Phys. **11**, 1022 (2015). Thermal sign-change trend: J. Shan *et al.*,
PRB **94**, 174437 (2016). Equation and table numbers: arXiv v1.

**Set-up** (`qinetic/experiments/nonlocal_pt.py`): Pt injector and detector strips on a magnetic film. The injector
makes a spin accumulation by the spin Hall effect (first harmonic) or heats the film (second harmonic). The magnon
chemical potential diffuses and relaxes over l_m and leaks into the detector through g_s, where the inverse spin Hall
effect turns it into a voltage. Two solvers: the exact 1D Pt|magnet|Pt network (CPBDW Sec. III A) and a
finite-volume solver for the lateral x-z cross-section (CPBDW Sec. III B, which used COMSOL).

**Reference.** Only closed formulas and numbers stated in the text (`reference.py`); no figure is digitized:
Eq. 10 (g_s), Eq. 14 (SMR), Eqs. 15-17 (1D limits), Eq. 20 (injector accumulation), Eq. 25 (equivalent circuit), the
values 0.06 g_mix, 9.6e12 S/m², 7.7 and 9.6 µV, 4e-3, and the Nat. Phys. fit function with l_m = 9.4 µm.

**How each parameter was fixed**

| quantity | paper | here |
|---|---|---|
| sigma_m, l_m | 5e5 S/m, 9.4 µm (fitted to the data) | inputs, as quoted |
| g_mix, g_s | 1.6e14 S/m² (from SMR), g_s = 0.06 g_mix = 9.6e12 S/m² | inputs; Eq. 10 gives 0.0575 g_mix |
| Pt | sigma_e = 2e6 S/m, l_s = 1.5 nm, theta = 0.11 | inputs, as quoted |
| geometries | A: w = 140 nm, t = 13.5 nm, t_YIG = 200 nm; B: 300 nm, 7 nm, 210 nm | as quoted; d is centre-to-centre (not stated in the paper) |
| Pt spin conductance | Eq. 1 and Eq. 20 use sigma_e/2; the 1D closed forms (Eqs. 15-17) use sigma_e/l_s | `spin_factor` f: default 1/2 (Eqs. 1, 20, and the LSSE Eq. 30); f = 1 reproduces Eqs. 15-17. eta differs by a factor 2 between the two readings |
| injector accumulation, geometry A | 9.6 µV at 100 µA | Eq. 20 with Table III gives 8.7 µV (geometry B gives 7.7 µV, as quoted). Most likely the device width differs from 140 nm; not resolved |
| regime statement | "sigma_m/l_m >> sigma_e/l_s >> g_s" (Sec. III A 3) | with Table II, sigma_m/l_m = 5.3e10 << g_s = 9.6e12 << sigma_e/l_s = 1.3e15 S/m². Interfaces limit only for d below 2 sigma_m/g_s ~ 0.1 µm, consistent with the saturation of eta_s below 100 nm stated in Sec. III C 2 |
| heat in the 2 omega solver | not modelled in CPBDW (T_m = T_p and the 1st harmonic only) | heater: uniform flux into a half-space (YIG ≈ GGG conductivity, as remarked in Sec. III B), kappa = 7 W/(m K); L from Table I with tau = 0.1 ps |

**Outcome** (`results/report.json`, figure `results/cornelissen2016_nonlocal.pdf`):

| check | paper | here |
|---|---|---|
| mu_s, geometry B, 100 µA | 7.7 µV | 7.71 µV |
| mu_s, geometry A, 100 µA | 9.6 µV | 8.73 µV (see above) |
| g_s / g_mix (Eq. 10, 300 K) | 0.06 | 0.0575 |
| SMR (Eq. 14, g_mix = 1.6e14) | 2.6e-4 (measured, used to fix g_mix) | 2.60e-4 |
| eta_s saturation (Eq. 25) | 4e-3 | 3.6e-3 |
| 1D eta(d) (Fig. 3) | 1/d below l_m, exp(-d/l_m) above | slope -1 (1-3 µm); decay length 9.400 µm |
| 1D limits (Eqs. 15, 17) | closed forms | network → closed forms (rel. 1e-3, the cross term 2 G_N G_m coth; 1e-6) |
| lateral, 1st harmonic (Fig. 7) | 1/d fit (A), exponential (B) | slope -0.96 (A, 1.5-5 µm); Nat. Phys. fit of B gives 9.48 µm for the input 9.4 µm |
| lateral, Onsager A→B vs B→A | — | 4e-14 |
| lateral grid refinement x2 | — | ≤ 1.2 % |
| R_nl / length | Fig. 7 (not digitized) | 882 Ω/m (A, d = 0.2 µm) to 0.71 Ω/m (B, d = 42.5 µm) |

**Second harmonic (prediction, not in CPBDW).** The bulk spin Seebeck current enters only through the boundaries:
the YIG|GGG interface below the heater and the heated contact. With an opaque heater interface (g ≤ 1e11 S/m²) the
signal changes sign with distance, and the sign-change distance grows with the YIG thickness (0.31, 0.51, 1.5, 3.2,
5.6 µm for t_YIG = 0.1, 0.2, 0.5, 1, 2 µm at g = 1e11 S/m²). This matches the trend reported by Shan *et al.* (2016).
With the transparent heater of CPBDW (9.6e12 S/m²) the injector refills the depletion below it and no sign change
appears up to 30 µm. The model leaves out the interfacial (T_e − T_m) spin Seebeck term, Kapitza resistances and
heat flowing into the detector; it is open whether these would move the sign change.

**Engine bridge** (`model.toml`, `run.py` step 5): a stack of square-lattice ferromagnetic layers with the YIG
stiffness. At 300 K and tau = 0.1 ps it gives sigma_m = 9.9e5 S/m, L = 3.7e3 A/m and kappa_m = 0.06 W/(m K). The 3D
parabolic forms give 5.0e5 S/m, 1.6e4 A/m and 2.1 W/(m K) (Table I). The layer is a 2D band with a narrow bandwidth
(8JS = 28 meV), so these are reported, not compared. The quick test checks the engine against the exact Boltzmann
integral of the 2D quadratic band.

**Note on Table I.** It prints sigma_m = 4 zeta(3/2)² e² J_s tau/(hbar² Lambda³). The direct Boltzmann integral gives
zeta(3/2) to the first power, and only that form agrees with the alpha_mu = (5/2) zeta(5/2)/zeta(3/2) of the same
table; L and kappa_m agree with the integral as printed. With the first power and tau = 0.1 ps, sigma_m = 4.96e5 S/m,
the value fitted in the paper. `parabolic_coefficients` also returns the printed form (`sigma_m_table`).

**Running.** `python run.py` (≈ 15 s, single core), then `python compare.py`. `quick_test.py` runs in the test suite.
