# Virtual edge-accumulation experiment: magnon spin Nernst effect with spin diffusion (Zhang and Cheng 2021), MnPS3

Set-up 3 of `docs/experiments_roadmap.md`, module `qinetic.experiments.edge_accumulation`.

**References** (`bib.txt`).
- H. Zhang and R. Cheng, *Spin Nernst effect of antiferromagnetic magnons in the presence of spin diffusion*,
  Phys. Rev. Applied **16**, 034035 (2021), arXiv:2103.06870: diffusion of the magnon spin with relaxation, interface
  conductance and metal leads; closed forms for the ISHE voltage (Eqs. 5, 6, the ballistic limit) and for the
  open-edge profile (Eq. 8); Figs. 2 and 3; estimates of the edge spin density.
- Shiomi *et al.*, Phys. Rev. B **96**, 134425 (2017), arXiv:1706.03978: Pt strips (55 nm, ~4 × 1 mm²) on MnPS3 in
  a temperature gradient; below T_N the Pt voltage shows an anomalous part that changes sign at low temperature
  (peaks near 30 K and 15 K), at most several tens of nV; they relate the sign change (~25 K) to D2 ≈ 0.3 meV through
  Cheng et al. No absolute ΔT-normalised numbers are given in the main text, so this comparison is qualitative.
- L. J. Cornelissen *et al.*, Phys. Rev. B **94**, 014412 (2016): magnon chemical potential, interface spin
  conductance (the formulation of the module).
- R. Cheng, S. Okamoto and D. Xiao, PRL **117**, 217202 (2016): the MnPS3 model (`model.toml`, as in
  `benchmarks/cheng2016_spin_nernst`).

**What is compared**

1. The ISHE voltage of identical contacts on both edges against Eq. (5), as a function of w/λ_m (d = λ_e) and of
   d/λ_e (w = 5λ_m), for (η_m, η_e) = (16, 16) (their Fig. 2) and three other pairs; the ballistic limit
   (w ≪ λ_m) and Eq. (6) (w ≫ λ_m, d ≫ λ_e). Agreement to machine precision; the maximum of V(d) at d ≈ 1.35 λ_e
   for η_m = η_e = 16 (their Fig. 2: maximum where d is comparable to λ_e).
2. The open-edge profile for w = 5λ_m against Eq. (8) (their Fig. 3).
3. The edge spin density with the numbers of their text (σ = 2.5×10⁻² k_B/ħ, λ_m = 1 µm, τ_m = 10 ns,
   ∂_xT = 0.1–1 K/µm): 6.5×10¹²–6.5×10¹³ ħ/m² per layer, against "roughly 10¹³–10¹⁴ ħ/m²" (a film of about ten
   layers is mentioned; ten layers would give 6.5×10¹³–6.5×10¹⁴; the text does not say which). Order of magnitude
   only.
4. Prediction for MnPS3 with the engine (α^s_xy, σ_m, χ; λ_m = 1 µm, τ = 5 ps, G = 1000 m/s in their units, Pt
   55 nm × 4 mm, λ_e = 1.5 nm, σ_c = 5×10⁶ S/m, θ_SH = 0.1, 1 K/mm, w = 1 mm): the edge accumulation and the ISHE
   voltage of side contacts vs T, and the temperature where they change sign. Coarse grid (N = 40): 33 K for
   D2 = 0.21 meV and 27.5 K for D2 = 0.3 meV, against the sign change of the anomalous Pt voltage of Shiomi et al.
   (their estimate ~25 K for D2 ≈ 0.3 meV). |V| ≲ 20 pV, far below their tens of nV: see the open points.

**Conventions (paper | here)**

| quantity | Zhang and Cheng | here |
|---|---|---|
| spin variables | ρ_↑, ρ_↓ (densities of the two magnon species), ρ_s = ρ_↑ − ρ_↓ | one spin chemical potential μ, s = χ μ (χ = Σ q² (−∂n/∂ε) from the bands) |
| spin Nernst source | j^↑_y = −σ_↑ ∂_xT, σ_↑ = −σ_↓ = σ | j_y = α_xy ∂_xT (engine transport Hall coefficient, j_c = −α_cb ∂_bT): α_xy ∂_xT ↔ −2σ ∂_xT |
| diffusion | D_m ∂_yρ, λ_m = √(D_m τ_m) | σ_m ∂_yμ, D = σ_m/χ, λ = √(D τ_s); σ_m from the engine's 'zeeman' drive (checked against the Boltzmann formula) |
| interface | G(ρ_γ ∓ ρ_R), G in m/s, per species | j = G_s(μ − μ_e), G_s = G χ (1/(J m² s)) |
| lead | D_e, λ_e, density ρ_R, factor 2 for the total spin | σ_e = σ_c/(4e²) for μ_e = μ_↑ − μ_↓; η_e(here) = G_s λ_e/σ_e = 2 η_e(theirs) |
| η_m | G λ_m / D_m | G_s λ/σ_m (identical) |
| voltage | Eq. (5) in units of −∂_xT σθ_s L/(e G λ_e) | V = (2eθ_SH/σ_c) l ⟨j_e⟩; V(here) = V_Eq5 × S θ l/(e G_s λ_e), S = α_xy ∂_xT (the factor 2 of the total spin) |
| sign | ρ_s odd in y, sign set by ∂_xT | the same; the spin current is even in y, so identical strips on both edges give the same voltage for the same orientation |

**Approximations.** A bar long compared with λ (ends ignored), uniform ∂_xT, side contacts with the spin current
flowing in the plane into the metal; the longitudinal spin Seebeck current is absent (compensated collinear
antiferromagnet at zero field).

**Open points.**
- Geometry of Shiomi et al.: the Pt is deposited on the top surface near the edges. A spin current entering the Pt
  along z with spin along z gives no ISHE voltage (E ∝ j_s × s). A finite signal needs the in-plane component of
  the Néel vector of MnPS3 (moments tilted from c*), the side faces of a thick crystal, or the spin current along y
  inside the Pt; the module covers side contacts only. This and the unknown ΔT, G and λ_m explain why the
  predicted pV are not compared with their nV.
- λ_m, τ_s and G are inputs (not computed by the engine).
- Shiomi et al.: author list of the bibliographic entry to be checked against the journal.

**Running.** `python3 benchmarks/zhang2021_edge_accumulation/run.py` (engine at N = 150 for 2 × 25 temperatures;
a few minutes), then `compare.py`. Quick checks: `pytest benchmarks/zhang2021_edge_accumulation/quick_test.py`
(about 2 s).
