# Wang, Zhu and Su: magnon spin photogalvanic effect from the Aharonov–Casher phase

Y. Wang, Z.-G. Zhu and G. Su, *Magnon spin photogalvanic effect induced by Aharonov-Casher phase*,
arXiv:2307.10882 (v2, 2024; earlier title *Magnon spin photogalvanic effect in collinear ferromagnets*; no journal
reference found). Sec. III.1–III.2, Fig. 3(a)–(b). BibTeX: `bib.txt`.

**Why this case.** It uses the package's **default** light coupling: the electric field enters through the
Aharonov–Casher phase, K(k) → K(k + A) with A = λ E × ẑ and λ = gμ_B/(ħc²) (their Eqs. 1, 11). Nothing goes in
`model.light`. The engine runs exactly as `qkt run` does. `experiments.photocurrent_detection` only rotates the
field polarization (E → E × ẑ) and converts units.

**What is compared.** The breathing kagome ferromagnet with DMI (their Eqs. 35–36): bands and the topological
transition (Fig. 3a), the LP response η^xxx versus the breathing δ (Fig. 3b), the selection rules (Table 2), and
the magnitude estimate for Lu₂V₂O₇ (Sec. III.2).

## How each parameter was fixed

| quantity | paper | here |
|---|---|---|
| J, D | caption: J = 3.405 meV, D = 1.02 meV | **J = 1, D = 0.3**: the band energies of Fig. 3(a) (Γ: 0, 4.96, 7.04; K: 2.48, 3.52, 6.00) are those of J = 1 "meV". Same D/J as the caption. `run.py` also runs the caption reading |
| η (strain response) | not given | **η = 2**: closes the K-point gap at δ_c = 0.05, as stated. The crossing energy (2.91) matches Fig. 3(a) |
| breathing | J_± = (1 ∓ √3ηδ)J, D_± likewise; bond vectors (1 ± δ)a_i | intracell (up) bonds of length 1 + δ with J_+, D_+; intercell 1 − δ with J_−, D_−. DMI signs from the triangle orientation (package rule) |
| ħΩ, T | 0.15, 50 K | ħΩ = 0.15, T = 4.309 (k_B·50 K in meV) |
| damping | ς = αΩ = 1.5·10⁻³ (α = 10⁻²) | γ = 0.04, 0.02, 0.01. A grid cannot resolve 1.5·10⁻³ near a Dirac point. The shift (τ⁰) parts converge as γ → 0; the injection part does not |
| field | E(t) components E^{α₁}(Ω)E^{α₂}(−Ω) | E ∥ x, unit engine amplitude (`Coupling("ac").engine_pol`: A ∥ −y) |
| magnitude | Lu₂V₂O₇: a = 7.024 Å, J₁ = 3.405 meV, T = 50 K | NN distance a/2 = 3.512 Å, kagome layers a/√3 = 4.06 Å apart, energy unit 3.405 meV |

Signs are not compared. The sign of η^xxx depends on the DMI orientation, the spin-current convention and the
orientation of A.

## Outcome

Quick checks (`quick_test.py`, ~1.5 s):

- Fig. 3(a) is reproduced: bands within 0.02 of the figure, K gap closing at δ_c = 0.05 with η = 2, crossing at
  2.91. The −K gap stays open (2.08), so the transition happens in one valley and the bands are non-reciprocal,
  ε(k) ≠ ε(−k). The paper's nonzero Drude term relies on this.
- Selection rules (Table 2): J = 0 at δ = 0 (inversion); with C₃ only the trefoil survives. There is no
  polarization-independent and no helicity-odd current (10⁻¹⁰ on a C₃-symmetric grid).
- Shape: J_x(δ) keeps one sign and grows with δ, as does the paper's total away from δ_c. The injection part
  peaks near δ_c, at the transition where the K gap falls below ħΩ (the paper: 0.049).

Converged run (`run.py`, cluster, ~1 h): δ ∈ [0, 0.08] in steps of 0.0025, N = 600 (γ = 0.04, 0.02, 0.01), N = 900
(γ = 0.01), the caption reading, and the polarization response at δ = 0.03 and δ_c. `compare.py` → `results/`. A
reduced dry run ran end to end.

| paper | here |
|---|---|
| Fig. 3(a): δ_c = 0.05, (−1,0,1) → (0,−1,1) | δ_c = 0.05 with η = 2 (η not given in the paper) |
| Fig. 3(b): LP response zero at δ = 0 | zero to 10⁻¹⁴ |
| Fig. 3(b): η_Inj peaks at δ ≈ 0.049 | injection part peaks near δ_c (pending converged grids) |
| Fig. 3(b): η_total(0.075)/η_total(0.025) ≈ 9.7, Drude-dominated, ~δ² | ≈ 2.8 (γ = 0.04), ~δ: **differs**. The bulk of the package current is the "vertex" part (field-dependent current on N₀, which contains the paper's Drude-type term Σ v ∂∂g). Units and conventions of the figure are unclear (see below) |
| Fig. 3(b): spike of the total at δ_c (η_Inj + η_Rec ≈ +11) | no spike at γ ≥ 0.02 (|inj| ~ 8 % of total). The resonance needs γ ≲ ħΩ = 0.15 *and* a grid resolving the Dirac cone: pending |
| Sec. III.2: σ ~ 10⁻² e/V = 1.6·10⁻²¹ C²/J, E ~ 10³ V/m → J_s ~ 10⁻² eV/cm² | σ ≈ 7·10⁻³⁴ C²/J at δ_c (12 orders smaller). J_s ≈ 2·10⁻²⁸ J/m² at E₀ = 10³ V/m (≈ 10⁻¹³ eV/cm²) |

Status: **differs (magnitude explained; δ dependence open)**.

## Findings on the paper

1. **The magnitude estimate is off by ~12 orders of magnitude.** The vertex is λ E a with λ = gμ_B/(ħc²)
   = 1.96·10⁻⁶ m⁻¹ per V/m. For E₀ = 10³ V/m and a/2 = 3.5 Å this gives A·a ≈ 3·10⁻¹³, and the current scales as
   (A a)². Their stated σ and J_s are also mutually inconsistent: σE² = 1 eV/cm², not 10⁻² eV/cm². The paper
   factors ν_c = g²μ_B²/(ħ²c⁴) out of its conductivities (Table 1). Leaving ν_c out of the estimate would explain
   much of the gap. In general the AC vertex is ε a/(ħc) ~ v_magnon/c ~ 10⁻⁶ of a Zeeman vertex of the same light
   wave (`photocurrent_detection.ac_to_zeeman_ratio`). An electric-field-driven magnon photocurrent of measurable
   size therefore needs a magnetoelectric vertex (Fujiwara et al.: exchange striction, not relativistically small).
2. The "injection" of Table 1 carries the prefactor ς: ς·Lorentzian → πδ(ħΩ − ε) is τ-independent. This
   contradicts the usual injection ∝ τ. The text acknowledges it ("remains finite as τ → 0"). In the package the
   resonant injection is ∝ 1/γ. The off-resonant diagonal source is τ⁰ and lands in `inj`.
3. ς denotes both the damping αΩ and a polarization sign (±1) in Table 1. This makes the Drude and rectification
   expressions ambiguous.

## Not reproduced, and what would be needed

- **Fig. 3(c)–(d)** (uniaxial strain δ′, CP responses): the paper's δ′ model modifies only some matrix elements
  of H (H₀ = J diag(4, 2(2+δ′), 2(2+δ′)), γ₂′ = (1+δ′)γ₂). That is not a spin model with consistent bond lengths. A
  test in `tests/test_experiments_photocurrent.py` checks instead that breaking C₃ allows the CP and
  polarization-independent currents.
- **Gilbert damping** ς = αΩ at α = 10⁻² cannot be resolved on a uniform grid near the Dirac point. An adaptive
  k-mesh, or a δ-function (tetrahedron) evaluation of the resonant parts, would be needed.
- The engine does not split Drude / BCD / rectification as Table 1 does. A per-term decomposition in the length
  gauge would allow a term-by-term comparison.
