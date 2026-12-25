# Triangular-lattice Heisenberg antiferromagnet: harmonic structure factor of the 120° order (non-collinear)

M. Mourigal, W. T. Fuhrman, A. L. Chernyshev, M. E. Zhitomirsky, *Dynamical structure factor of the
triangular-lattice antiferromagnet*, Phys. Rev. B **88**, 094407 (2013), arXiv:1306.1231 (equations quoted from
arXiv v3). Zero-point reduction: A. V. Chubukov, S. Sachdev, T. Senthil, J. Phys.: Condens. Matter **6**, 8891 (1994);
A. L. Chernyshev and M. E. Zhitomirsky, Phys. Rev. B **79**, 144416 (2009).

**What is compared.** The paper computes the structure factor beyond LSWT (decays, two-magnon continuum). Its
harmonic limit (Λ± = 1, A₁₁ = δ(ω − ε)) is the one-magnon LSWT structure factor computed by `experiments/neutron.py`
with the rotated local frames of the BdG builder: the test is that the package, which never uses the rotating-frame
trick of the paper (it diagonalizes the 6×6 BdG problem of the three-site magnetic cell), reproduces the
rotating-frame formulas.

**Reference** (`reference.py`): Eq. (11) ε_q = 3JS√((1−γ_q)(1+2γ_q)); Eq. (14) local-frame weights with
(u ∓ v)² = (A_q ± B_q)/ε_q, A_q = 3JS(1 + γ_q/2), B_q = −(9/2)JSγ_q; Eqs. (4), (5) laboratory frame:
S^out(q) = S^{yy}_loc(q) = (S/2)√((1−γ)/(1+2γ)), S^in-plane(q) = ½[S^{xx}_loc(q+Q) + S^{xx}_loc(q−Q)] with
S^{xx}_loc = (S/2)√((1+2γ)/(1−γ)); ΔS = ½[⟨A/ε⟩ − 1] by quadrature (split at the singular points Γ, K).

| quantity | paper | here |
|---|---|---|
| lattice, order | unit spacing, Q = (4π/3, 0), spins in the x₀–z₀ plane, out-of-plane axis y₀ | √3×√3 cell, a₁ = (3/2, √3/2), a₂ = (0, √3); spin angles Q·r (0°, 240°, 120°) in the xy plane; out-of-plane axis z |
| exchange | J Σ⟨ij⟩ S_i·S_j | `heisenberg` shell 1, J = 1 |
| S | 1/2 (and 3/2) | 1/2 (the harmonic weights scale with S) |
| mixed terms of Eq. (4) | neglected | vanish identically in the harmonic one-magnon part (checked: the in-plane sum matches exactly) |

**Results** (`run.py`, ~15 s; `compare.py` → `results/report.json`, `results/triangular_neutron.png`)

| quantity | paper | here |
|---|---|---|
| ε at q, q ± Q (three modes of the magnetic cell), 4000 q | Eq. (11) | max error 2e-14 |
| out-of-plane weight | (S/2)√((1−γ)/(1+2γ)) | max relative error 2e-13 |
| in-plane (laboratory) weight | ½[S^{xx}_loc(q+Q) + S^{xx}_loc(q−Q)] | max relative error 2e-13 |
| ΔS (S = 1/2) | 0.261 (published); 0.2613033 (quadrature) | 0.2613033 (grid extrapolation, difference 9e-9) |
| sum rule, first moment, detailed balance | exact LSWT identities | 1e-15, 3e-15, 4e-14 |
| maps along Γ–K–M–Γ | harmonic panels of Fig. 3 | `results/triangular_neutron.png` (visual) |

Outcome: **passed**. The beyond-LSWT features of the paper (decays, the two-magnon continuum, the 1/S
renormalization) are outside the one-magnon LSWT module.
