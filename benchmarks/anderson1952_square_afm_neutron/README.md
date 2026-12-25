# Square-lattice Heisenberg antiferromagnet: LSWT neutron structure factor (collinear)

P. W. Anderson, *An approximate quantum theory of the antiferromagnetic ground state*, Phys. Rev. **86**, 694 (1952)
(dispersion, zero-point reduction); the one-magnon LSWT structure factor as in A. B. Harris, D. Kumar, B. I. Halperin,
P. C. Hohenberg, Phys. Rev. B **3**, 961 (1971); general formalism: S. Toth and B. Lake, J. Phys.: Condens. Matter
**27**, 166002 (2015).

**Model.** H = J Σ⟨ij⟩ S_i·S_j, J = 1, S = 1/2, nearest-neighbour distance a = 1, Néel order along z, BdG builder
(`[model] bdg = true`: `experiments/neutron.py` needs the local frames). Two-site checkerboard cell; q is the physical
momentum (extended zone), so the magnetic-cell folding plays no role.

**Reference** (`reference.py`, closed formulas, no package code): ε(q) = 4JS√(1−γ²), γ = (cos q_x + cos q_y)/2;
S^xx = S^yy = (S/2)√((1−γ)/(1+γ)) δ(ω−ε), S^zz = 0 (one magnon); first moment ∫ω S^xx dω = 2JS²(1−γ);
ΔS = ½[⟨(1−γ²)^(−1/2)⟩ − 1] by adaptive quadrature.

**How each quantity was fixed**

| quantity | paper | here |
|---|---|---|
| exchange | J Σ⟨ij⟩ S_i·S_j, J > 0 | `heisenberg` shell 1, J = 1 (same convention) |
| structure factor | S^{αβ}(q,ω) per spin, transverse weight (S/2)√((1−γ)/(1+γ)) per component | `neutron.lswt_modes`: S^{ab} = (1/N_s) Σ p_m ⟨m|(S^a_q)†|n⟩⟨n|S^b_q|m⟩ δ(ω−E_nm), per spin |
| ΔS | 0.197 (Anderson) | `neutron.mean_occupation` on extended-zone grids N = 50…400, extrapolated in 1/N |
| neutron intensity | (δ_ab − Q̂_aQ̂_b) S^{ab}, |F(Q)|² | `neutron.intensity`; Cu²⁺ ⟨j0⟩ form factor and a = 3.9 Å for the figure only |

**Results** (`run.py`, about 10 s; `compare.py` → `results/report.json`, `results/square_afm_neutron.png`)

| quantity | paper / closed form | here |
|---|---|---|
| ε(q), 4000 random q | 4JS√(1−γ²) | max error 4e-14 |
| S^xx, S^yy | (S/2)√((1−γ)/(1+γ)) | max relative error 1.3e-12 |
| one-magnon S^zz | 0 | 0 |
| first moment of S^xx | 2JS²(1−γ) | max error 4e-15 |
| ΔS (S = 1/2) | 0.197 (Anderson 1952); 0.1966020 (quadrature) | 0.1966020 (grid extrapolation; difference 6e-9) |
| Σ_b ∫S^bb dω, zone average | S(1 + 2⟨n⟩) at T = 0, 0.5, 1 | equal to 1e-13 |

Outcome: **passed**. The longitudinal two-magnon continuum and the Bragg peaks are not part of the one-magnon
structure factor (see `neutron.py`).
