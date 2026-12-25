# Kondo and Akagi (2022): nonlinear magnon spin Nernst effect, strained honeycomb antiferromagnet

H. Kondo and Y. Akagi, *Nonlinear magnon spin Nernst effect in antiferromagnets and strain-tunable pure spin
current*, Phys. Rev. Research **4**, 013186 (2022), arXiv:2109.09464 (`bib.txt`).

**Model** (their Eq. 11): H = J1 Σ⟨ij⟩₁ S_i·S_j + J2 Σ⟨ij⟩₂ S_i·S_j − κ Σ_i (S_i^z)², a collinear Néel honeycomb
antiferromagnet without DMI. ⟨ij⟩₂ are the vertical nearest-neighbour bonds and ⟨ij⟩₁ the two other directions.
"Strain" means J1 ≠ J2 only: their magnon Hamiltonian (Eq. 12) keeps the undeformed hexagonal bond vectors in
γ(k). So the model here uses bond-direction exchange (`[[interaction]]` with `direction = [...]`), not the
`[strain]` table, which would also deform the lattice and the Brillouin zone.

**Observable.** The second-order term of their Eq. (10), the spin current linear in τ and quadratic in ∇T
(an "extended Berry-curvature dipole"):

    J^S_y = τ(∇T)²/(ħ V T0) Σ_n ∫_BZ d²k c1(ρ0(E_n)) ∂_kx[E_n (Ω_n↑ − Ω_n↓)],   T(x) = T0 − x∇T.

In the package this is the τ¹ spin coefficient α^(1)_{y;xx} (`responses.second_order(g, T, "spin", "gradient")[1]`).

**Reference** (`reference.py`). Their formulas, implemented independently of the package in their own frame: γ(k)
and E(k) (Eq. 12); Ω↑ from the definition below Eq. (10), in closed form, checked against the definition with
numerical eigenvectors (`quick_test.py`); and Eq. (10) both as written (extended dipole by finite differences)
and integrated by parts. It reproduces their Fig. 3 (minimum −0.180 at J1S = 0.1, +0.033 at J1S = 1.5, zero
at J1 = J2) and their Fig. 5(b) (I2 = 0.191, 0.167, 0.118, 0.088, 0.056 at 10, 20, 40, 60, 100 K, against
about 0.189, 0.165, 0.118, 0.088, 0.056 read off the figure). This confirms how the normalisation was read.

**How each parameter and convention was fixed**

| quantity | paper | here |
|---|---|---|
| lengths | lattice constant 1, nearest neighbour 1/√3, vertical bond along y | nearest neighbour 1, vertical bond along y: k_theirs = √3 k_ours, no rotation. Found by matching the bands (error 1e-14) |
| Berry curvature | Ω↑ = −2 Im[(∂_kxψ↑)† Σ_z (∂_kyψ↑)] | Ω_ours(band L > 0) = −3 Ω↑. The 3 is the length² factor; the sign is the package's curvature sign and band labelling. Error 1e-13 |
| spin | J^S = ħ(J↑ − J↓); ↑ = magnon of the down-spin sites, carries +ħ | spin in units of −ħz (a magnon on an up site counts +1), so j_ours = −J^S/ħ |
| coefficient | J^S_y = τ(∇T)² C /(ħ V T0); Fig. 3 plots C (τ/(ħVT0) = 1, ∫d²k without (2π)⁻², their k units) | j_y = −τ α^(1)_{y;xx} (∂_xT)² per cell, so α^(1)_{y;xx}/A_cell = √3 C /((2π)² T0). No symmetrisation factor (a = b = x) |
| τ | relaxation-time Boltzmann equation, relaxing to the local equilibrium at 1/τ | statistical (real-gradient) drive, relaxing to the local equilibrium at 1/τ; same power τ¹ |
| Néel order | up spins (red, Figs. 1 and 4) at the lower end of the vertical bonds | `spins = [-1, 1]` (A upper, B lower). This matches γ(k) of Eq. (12) with b_r = N^(−1/2) Σ_k e^{ik·r} b_k. The effect is odd in the Néel vector, so this fixes the sign |
| anisotropy | −κ(S^z)², d = 2J1S + J2S + 2κS | `K = −κ`, `quantum_anisotropy = false` (the large-S 2κS) |
| values | Fig. 3: J2S = 1, κS = 0.01, T0 = 0.1, J1S ∈ [0, 1.5]; Fig. 5(b): J1 = 2.0, J2 = 1.54 meV, κS = 0.0086 meV, S = 5/2 | the same; T in K through k_B = 0.08617 meV/K |
| local vs transport | Eq. (10) is a transport current: the Matsumoto–Murakami formula with the non-equilibrium distribution | the package's second-order coefficient is the local current (no magnetization subtraction at second order); see below |

**Outcome**

- Bands and Berry curvature agree to machine precision.
- **The raw package coefficient is not Eq. (10).** It has the opposite sign, and the ratio is not constant:
  at T0 = 0.1, raw/Eq. (10) = −2.07, −2.80 and −3.93 for J1S = 0.1, 0.5 and 1.5, and it is −1.02 at T0 = 0.3,
  J1S = 0.5. Diagnosis,
  exact on every grid (`quick_test.py`): define G(T) as the package's equilibrium spin-magnetization formula
  (`responses.magnetization`, Σ_n [s ρ m_n − Ω_n q_n ∫_E^∞ ρ]) evaluated on the τ-linear Drude distribution,
  ρ → v_x ∂_Tρ, which turns ∫_E^∞ρ into v_x c1(ρ) (their Eq. 6). G splits into a self-rotation part G_self and a
  Berry part G_Berry. Then
  * the raw package α^(1)_{y;xx} equals −d_T G_self: the local current is the curl of the self-rotation spin
    moment carried by the Drude distribution;
  * Eq. (10) equals +d_T G_Berry: its by-parts form is (1/T) Σ ∫ c1 ∂_kx(EΩ) = d_T Σ ∫ v_x Ω c1 (their Eq. 7).

  So **Eq. (10) = raw + d_T G**. This is the package's local coefficient plus the T derivative of the
  non-equilibrium magnetization of the τ-linear distribution: the same "local + d_T M" correction the package
  applies to transport coefficients at linear order, which it does not apply at τ¹ at second order. With this
  correction (`run.transport_correction`) the package reproduces Eq. (10) to 1e-13 on the same k grid. The
  correction is post-processing of package band quantities (`geometry`, `V`, `Q`), not a change of the package.
- Convention-independent features of the raw package coefficient (checked in `compare.py`):
  * it vanishes at J1 = J2 (C3; residual about 1e-7, the grid error) and at J1 = 0 (isolated dimers);
  * it changes sign only at J1 = J2;
  * it is odd under Néel reversal;
  * the τ² and τ⁰ spin terms vanish;
  * it has the vector structure j = τ(Λ·∇T)(ẑ×∇T), i.e. y;yy = x;xx = 0 and x;xy = −y;xx/2. Λ lies along the
    perpendicular of the strong bond and rotates by ±120° with it when the strong bond is moved to the other
    two directions ("strain-tunable direction").
- Converged numbers: `results/report.json`; figure: `results/kondo2022.pdf`.

**Inconsistencies in the paper** (none affects the comparison):
1. The text (Sec. IV) says the spin current flows along +y for J1 < J2. Eq. (10) and Fig. 3 both give
   J^S_y < 0 there, and (∇T)² does not depend on the sign of the gradient. Our reference follows Eq. (10), which
   reproduces Fig. 3.
2. Fig. 5(b) labels I2 in meV·nm·K⁻¹, but its numbers are those of lattice constant 1 (no length unit applied).
3. Footnote [68] says there is no (∇_xT)(∇_yT) term. The extended dipole is a vector, so for a general gradient
   the Cartesian components do contain it (x;xy = −y;xx/2 above). The footnote holds for the component
   perpendicular to a gradient of fixed direction.
4. Eq. (14) (with DMI) has equal diagonal entries in each Bogoliubov block, which gives √((d ∓ Δ)² − |γ|²)
   rather than the usual √(d² − |γ|²) ± Δ. The linear part (Fig. 5(a), I1) is therefore not used here; the
   linear magnon spin Nernst effect is covered by `zyuzin2016_spin_nernst` and `cheng2016_spin_nernst`.

**Not covered:** the diamond lattice (Eqs. 25–27, Fig. 8(c); 3D). The square lattices with bond dependence
(Eqs. 21–24, Fig. 8(a, b)) are 2D, but they need explicit `bonds` lists because the `direction` filter does not
tell +x from −x; they would be a natural extension.

**Running.** `python3 benchmarks/kondo2022_nonlinear_spin_nernst/run.py`: about 60 calls of `second_order` at N =
200–300, a few minutes on one node. Then `compare.py`. Quick checks: `pytest
benchmarks/kondo2022_nonlinear_spin_nernst/quick_test.py` (about 1 s).
