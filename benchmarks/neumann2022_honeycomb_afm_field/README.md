# Neumann, Mook, Henk and Mertig (2021): thermal Hall effect across magnetic and topological transitions

R. R. Neumann, A. Mook, J. Henk and I. Mertig, *Thermal Hall effect of magnons in collinear antiferromagnetic
insulators: signatures of magnetic and topological phase transitions*, arXiv:2109.00278.

**Model** (their Eqs. 1-4, MnPS3): honeycomb antiferromagnet with XXZ exchange and the bond-dependent term J_a,
an anisotropy A on sublattice A only, and an out-of-plane field. Parameters: J = 1.54, Jz = 1.541, Ja = 0.02 meV,
S = 5/2, and A = 0 (bulk) or 0.1 meV (substrate).

**Reference.**
- The closed critical fields (Eqs. 5 and 6) and Table I. With K = A, the equations give the table to 4 digits.
- The Chern numbers C1 ∈ {0, −1, +1} of the lower band.
- κ_xy(B) at 1, 4.2, 15 and 30 K (Fig. 2b; image only).

| quantity | paper | here |
|---|---|---|
| exchange | 1/(2ħ²) Σ⟨ij⟩ S_i^T M S_j over ordered pairs | each bond once (`exchange` bonds); confirmed by Eqs. (5), (6) |
| bond angles | θ = 0, 2π/3, −2π/3 (Fig. 1) | θ = 0 on the vertical bond, ±2π/3 on the other two. A rigid change of the assignment is a spin rotation about z, a symmetry of the rest of H; the mirror-image assignment can flip the sign of κ, which is therefore compared only up to sign |
| anisotropy | −A Σ_{i∈A} (S^z)² | K = [−A, 0], classical (`quantum_anisotropy = false`); K of Eqs. (5), (6) is A |
| field | +gμ_B B_z Σ S^z (favours S^z < 0) | Bz = −gμ_B B |
| Chern number | C = −(1/2π)∫Ω | lattice (Fukui–Hatsugai–Suzuki) Chern number of the lower particle band with the bosonic metric; the pattern of the transitions is compared |
| κ_xy | Eq. (8), 2D, divided by the interlayer distance 7.278 Å | per-cell value / cell area × k_B meV/ħ / 7.278 Å, in W/(K m) |

**Outcome:** `results/report.json` and `results/neumann2022.pdf`.

**Spin-flop orientation.** In the spin-flop phase the classical energy does not fix the in-plane angle φ of the
moments: the J_a terms of the three bonds add up to Σ cos(θ + 2φ) = 0. The magnon bands and their Chern numbers
depend on φ. With the moments along x (φ = 0), the transition B₂^(t) appears at 1.9 meV, as in Table I. With
φ = 15°–90° the lower band stays trivial up to ≈ 2.5 meV. The selection of φ, presumably by order by disorder, is not
discussed in the paper. `run.PHI` fixes it.
