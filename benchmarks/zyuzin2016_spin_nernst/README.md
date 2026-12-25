# Zyuzin and Kovalev (2016): magnon spin Nernst effect, honeycomb antiferromagnet

V. A. Zyuzin and A. A. Kovalev, *Magnon Spin Nernst Effect in Antiferromagnets*, PRL **117**, 217203 (2016),
arXiv:1606.03088.

**Model** (their Eq. 10): H = J Σ⟨ij⟩ S_i·S_j + D Σ⟨⟨ij⟩⟩ ν_ij [S_i × S_j]_z, with J > 0, no anisotropy and no field.
Energies are in JS, with S = 1.

**Reference.** Their closed formulas are implemented independently of the package, in their own frame
(`reference.py`): the bands (Eq. 13), the Berry curvature (Eq. 16), the spin Nernst coefficient (Eq. 15) and
the low-T law (Eq. 17).

**How each parameter was fixed**

| quantity | paper | here |
|---|---|---|
| lengths | lattice constant 1; nearest neighbour 1/√3 | nearest neighbour 1, so k_theirs = √3 R(150°) k_ours. Found by matching the bands (error 1e-14); the D sign is the same in both frames |
| Berry curvature | their units | Ω_ours = 3 Ω_theirs (length²) |
| α^s_xy | J_O = −α^s ∇T, per area, spin density a†a − b†b | same sign convention, per area (dimensionless, units of k_B) |
| D | 0.1 J and 0.2 J in their figures | 0.05, 0.1, 0.2 J |

**Outcome**

- Bands and Berry curvature agree to machine precision.
- α^s_xy(T) is **exactly half** of their Eq. (15) at every T and D, and the low-T law is T⁴ as in Eq. (17). The
  factor 2 is a counting convention: Eq. (15) sums the two blocks of the 4×4 Nambu Hamiltonian, and block II
  (β_k, α_−k) holds the same magnons as block I (α_k, β_−k). Counting every magnon once (as Cheng, Okamoto and Xiao
  do, Eq. 10 of their PRL) gives the result of the package. Eq. (17) carries the same factor: their Eqs. (15) and
  (17) agree with each other to 0.2 % at T = 0.02 JS.
- Converged numbers: `results/report.json`; figure: `results/zyuzin2016.pdf`.
