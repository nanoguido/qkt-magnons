# Du et al. (2017): NV relaxometry of a magnon gas with a chemical potential

C. Du, T. van der Sar, T. X. Zhou, P. Upadhyaya, F. Casola, H. Zhang, M. C. Onbasli, C. A. Ross, R. L. Walsworth,
Y. Tserkovnyak, A. Yacoby, *Control and local measurement of the spin chemical potential in a magnetic insulator*,
Science **357**, 195 (2017), arXiv:1611.07408 (equations quoted from arXiv v1).

**What is compared.** Eq. (1) of the paper: Γ±(μ) = n(ω±, μ) ∫ D(ω±, k) f(k, d) dk + Γ⁰ with the Rayleigh–Jeans
occupation n = k_BT/(ħω − μ), and the resulting Eq. (2), μ = ħω±(1 − Γ±(0)/Γ±(μ)), used to measure μ. In the package
the magnon chemical potential enters the occupation of the LSWT structure factor (`neutron.lswt_modes(mu=...)`,
`structure_factor(thermal='omega')`), and the NV rate follows from `nv_relaxometry.relaxation_rate(mu=...)`. The
identity does not depend on the magnet, the transfer function f(k, d) or the spectral density; it tests that μ enters
the rates only through the thermal factor, and shows where the Rayleigh–Jeans form stops holding.

**Model** (`model.toml`): a 2D proxy of the film (YIG is a 3D film; the identity is independent of this), honeycomb
FM, S = 1/2, J = 1 meV, a = 4 Å, gap (field) h × 1.5 GHz; NV frequency f = 2.0 GHz, axis z, height d = 5 nm;
magnon linewidth 2 % of h(f − f_gap); μ = 0 … 0.95 × gap.

| quantity | paper | here |
|---|---|---|
| occupation | Rayleigh–Jeans k_BT/(ħω − μ) (room temperature) | Bose–Einstein n_B(ε − μ) in the structure factor; T = 300 K, plus 4 K and 0.1 K |
| rate | Γ± of the m_s = 0 ↔ ±1 transitions | `gamma` = (Γ_abs + Γ_em)/2 ∝ ½ coth((ħω − μ)/2k_BT); equals Γ_abs ≈ Γ_em in the Rayleigh–Jeans regime |
| offset Γ⁰ | subtracted | 0 (no other relaxation channel) |

**Results** (`run.py`, ~15 s; `compare.py` → `results/report.json`, `results/du2017_mu.png`)

| quantity | paper | here |
|---|---|---|
| Eq. (2) at 300 K | μ recovered | max \|μ_ext − μ\|/ħω = 3e-9 (relative 1.5e-8, the (ħω/k_BT)² correction) |
| Eq. (1) at 300 K: Γ(μ)(ħω − μ) | constant | spread 8e-9 |
| Γ_abs/Γ_em | — | exp(−(ħω − μ)/k_BT) to 2e-11 |
| Eq. (2) applied at 4 K / 0.1 K | not addressed (room temperature) | μ underestimated by up to 9e-5 / 13 %, equal to the closed Bose expression of reference.py to 1e-14 |

Outcome: **passed**. Γ(0)/Γ(μ) depends only on the thermal factor, so Eq. (2) holds whenever the Rayleigh–Jeans
form does (k_BT ≫ ħω), whatever the magnet; below ~1 K at GHz frequencies the Bose form of reference.py must be
used instead.
