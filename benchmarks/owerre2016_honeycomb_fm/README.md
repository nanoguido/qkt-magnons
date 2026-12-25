# Owerre (2016): thermal Hall effect of the honeycomb ferromagnet with NNN DMI

S. A. Owerre, *Topological honeycomb magnon Hall effect: A calculation of thermal Hall conductivity of magnetic spin
excitations*, J. Appl. Phys. **120**, 043903 (2016), arXiv:1603.04331. Equations are quoted from arXiv v6.

**Model** (their Eq. 1): H = −J Σ⟨ij⟩ S_i·S_j − J′ Σ⟨⟨ij⟩⟩ S_i·S_j + Σ⟨⟨ij⟩⟩ ν_ij D ẑ·(S_i × S_j) − h Σ_i S^z_i,
with J, J′ > 0. Fig. 2 and Fig. 3 use S = 1/2, J = 1, J′ = D = 0.1 J and μ_B B = 0.1. Units: J = k_B = ħ = 1.

**Reference.** `reference.py` implements the paper's closed formulas independently of the package, in the paper's
frame: the Bloch Hamiltonian (Eq. 3), the bands (Eq. 4), the Berry curvature (Eq. 7, evaluated from the 2×2 matrix
of Eq. 3), the Chern numbers (Eq. 9), κ_xy (Eq. 12), its T → ∞ limit (Eq. 13), and the published low-T law
(Eq. 16). It also has the low-T asymptote of Eq. (12), derived here (see *Discrepancies*).

**How each parameter was fixed**

| quantity | paper | here |
|---|---|---|
| lengths | NN distance a (δ_μ of length a; a₁ = √3a x̂, a₂ = a(−√3, 3)/2) | a = 1, the same cell and orientation (sites A (0,0), B = A + δ₃ = (0,−1)). k map = **identity**, found by matching the bands (error 4e-15) |
| exchange | −J Σ S·S, −J′ Σ S·S, each pair counted once (checked: v₀ = z v_s + z′ v_s′ + h) | `heisenberg` shells 1 and 2 with J₁ = −J = −1, J₂ = −J′ = −0.1 (package: +J Σ_pairs S·S) |
| DMI | ν_ij D ẑ, ν = ±1 "for hopping from left to right and vice versa"; enters as h_z = 2 v_t sinφ ρ_k | `dmi` shell 2, Kane–Mele ν (automatic), **D_pkg = +D**: fixed by matching the Berry curvature of Eqs. (3)+(7) (error 4e-14). With D_pkg = −D the curvature is reversed |
| NNN vectors a_μ in p_k, ρ_k | "shown in Fig. 1"; only a₁, a₂ written | a₃ = −(a₁ + a₂) (the only C3 triad containing a₁, a₂). **Ambiguity:** the opposite triad flips h_z, i.e. the sign of D |
| field | −h Σ S^z, h = gμ_B B; Fig. 2 "in units of g = J = 1", μ_B B = 0.1 | Bz = h = 0.1. Checked: the gap at Γ is h (0.1000000) |
| S | spin 1/2 (Fig. 2 caption); band top 3.1 consistent with the figure | S = 0.5 |
| gap at K | 2Δ = 2·3√3 v_D = 6√3 DS (Fig. 2 caption) | 0.519615 = 6√3·0.05, exact |
| κ_xy | Eq. (12), per unit area of one layer, units k_B²T/ħ·(dimensionless); j = −κ∇T (Matsumoto–Murakami) | `responses.linear(...)["hall"] / cell_area` (and `linear_MM`, already per area). Same definition; independent of the unit of length |
| sign of κ | κ < 0 with C₋ = +1, Ω₋ > 0 (text and Fig. 2) | compared in the convention-free form **κ·C₋ < 0** (see *Discrepancies*: the sign of C₋ in the paper's own frame is not fixed by its equations) |

**What is compared** (`run.py`)

1. Bands and Berry curvature on a 90×90 grid (machine precision); gaps at Γ and K; Chern numbers.
2. κ_xy(T) for 0.02 ≤ T ≤ 10 (Fig. 2 parameters) against Eq. (12), computed three ways with the package: the
   documented interface `responses.linear` (dM/dT by a central difference with step 0.01 T), the same local term plus
   dM/dT with step 1e-5 T, and `linear_MM`.
3. The T → ∞ limit, Eq. (13): κ at T = 50, 100, 200, extrapolated in 1/T.
4. The low-T law at h = 0 (gapless Goldstone mode), 0.004 ≤ T ≤ 0.04.
5. Fixed sign: (J′/J, D/J) ∈ [0, 0.5] × [0.02, 0.5] at T = 1.5, h = 0.1 (as Fig. 4a) and (h, T) ∈ [0, 1] ×
   [0.05, 10] (as Fig. 4b). The ranges are ours: the figure axes are not in the text.

Cost: about 10–20 min on one core. Acceptance criteria: `compare.py` → `results/report.json`.

**Quick checks (local, N ≤ 90 except the reduced low-T smoke test)**

- Bands 3.6e-15, Berry curvature 4.5e-14, Chern numbers (−1, +1), gap Γ = 0.1, gap K = 0.519615 (exact).
- `linear_MM` = Eq. (12) to 4e-12 (0.05 ≤ T ≤ 10); local + dM/dT (small step) = Eq. (12) to 2e-6.
- Eq. (13): extrapolated package value 0.13983604 = Eq. (13) (relative 3e-9).
- Fixed sign: κ·C₋ < 0 everywhere in both scans, and package and reference signs agree everywhere.
- Low-T, h = 0: exponent 4.04 (T ≤ 0.01); Eq. (12)/asymptote extrapolates to 0.997 at T = 0.

**Discrepancies**

1. **Low-T law: T⁴, not T².** Eq. (16) gives T² for κ_E alone (the first term of Eq. 10). The transport κ_xy of
   Eq. (12) goes as T⁴ for h ≪ T ≪ JS, both in Eq. (12) evaluated numerically and in the package. Derivation: near
   Γ, h_y ∝ k³ sin3θ and h_z ∝ k³ cos3θ are the imaginary and real parts of k³, so
   Ω₋ = β k⁴ is isotropic, |β| = 3√3 v_D/(64 v_s), and
   κ_xy → −(βT/4π)(T/c)³ ∫₀^∞ x² c₂(n_B(h/T + x)) dx, with ε₋ ≈ h + c k², c = 3v_s/4 + 9v_s′/2.
   The paper's Eq. (15), Ω₋ ∼ α k_x²k_y², is not C3-invariant, and its α is twice our |β| (the angular averages also
   differ); its stiffness omits the J′ term. The local term of the package (before the magnetization current is
   removed) does go as T² (exponent 2.03), as Eq. (16): the T² is cancelled by the magnetization current.
2. **Sign of Eq. (8).** Eq. (8) as printed equals −Eq. (7) for the Hamiltonian of Eq. (3) (ratio −1.0000000 on the
   whole grid). Eq. (7) with our reading of a₃ gives C₋ = −1, Ω₋ < 0 near Γ and κ > 0 for D > 0; Fig. 2 (C₋ = +1),
   the text (Ω₋ > 0) and κ < 0 agree with Eq. (8). Either Eq. (8) carries a sign error, or the NNN triad is the
   opposite one. Both readings give κ·C₋ < 0, which is what is tested.
3. **Package, `responses.linear` at low T (fixed in the package since this case was written).** The transport
   Hall coefficient is the local term plus dM/dT. With dM/dT by a central difference of step 0.01 T, the two terms
   cancel below T ≈ gap and the error was amplified: 0.36 % at T = 0.1, 28 % at T = 0.02 (h = 0.1), 84 % at
   T = 0.004 (h = 0). With the analytic dM/dT now in the package, the agreement with Eq. (12) is 1e-9 at
   T = 0.02 and 3e-11 at T = 0.004 (h = 0). `linear_MM` no longer returns NaN at T = 0.004. The check
   "responses.linear, all T" is kept as the regression test.
4. `linear_MM` is per unit area (its docstring says "units k_B²/ħ"), while `responses.linear` is per cell.

**Open issues.** The Fig. 3 and Fig. 4 values are images and are not used. The sign of κ relative to the DMI
orientation of Fig. 1 is not testable (discrepancy 2).

**Band structure (their Fig. 2).** With the caption parameters (J' = D = 0.1J, μ_B B = 0.1, S = 1/2) the bands of
their Eqs. (3)-(4), and of the package, lie 0.45 above the plotted ones at K₊ and M. The plotted bands are reproduced
exactly with J' = 0 and a Zeeman energy 0.05 (Γ: 0.05, 3.05; K₊: 1.29, 1.81; M: 1.05, 2.05), with the same gap
6√3 DS. The figure was apparently drawn with these values (`benchmarks/report/paper_bands.py`).
