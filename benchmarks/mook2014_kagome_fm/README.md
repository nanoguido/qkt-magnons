# Mook, Henk and Mertig (2014): magnon Hall effect and topology of the kagome ferromagnet

A. Mook, J. Henk and I. Mertig, *Magnon Hall effect and topology in kagome lattices: A theoretical investigation*,
PRB **89**, 134409 (2014), doi:10.1103/PhysRevB.89.134409 (no arXiv version; equations quoted from the published
PDF).

**Model** (Eqs. 1, 3, 5; Sec. III): a kagome ferromagnet with nearest-neighbour exchange J_N, next-nearest-neighbour
exchange J_NN and nearest-neighbour DMI D. The DM vectors point along +z for counterclockwise A-B-C (Fig. 1c).
There is no anisotropy and no field. Units: meV, K, W/K (one kagome layer).

**Reference** (`reference.py`, independent of the package, in the paper's frame: lattice constant 1, Eq. 8). It
implements:
- the Bloch Hamiltonian of Eqs. (18)–(22), with analytic k-derivatives;
- the Berry curvature exactly as printed in Eq. (11);
- κ_xy (Eq. 12, with c₂ from Eq. 13), the Chern numbers (Eq. 14) and κ_lim (Eq. 34);
- the K-point levels (Eqs. 24–26) and the phase boundaries (Eqs. 27, 28);
- the numbers of the text: Fig. 3 phases, Fig. 5 parameters, Fig. 7 κ_lim = 4.33, −0.01, −4.05 ×10⁻¹¹ W/K, and
  Fig. 11 κ_lim = −2.12×10⁻¹² W/K with T_s = 113 K.

**How each parameter was fixed**

| quantity | paper | here |
|---|---|---|
| lengths | lattice constant a = 1; a₁ = (1, √3)/2, a₂ = (−1, √3)/2; NN distance 1/2 | package preset `kagome`, NN distance 1. **k_paper = 2 R(60°) k_pkg**, found by matching bands (5e-14). Any multiple of 60° works, because the bands have six-fold symmetry |
| site positions | "at the corners of the triangles"; bonds of Fig. 4 | A = 0, B = a₁/2, C = a₂/2 (the positions implied by Eqs. 20–22) |
| exchange | −½ Σ_{n≠m} J S·S (Eq. 1): each pair once | J₁ = −J_N, J₂ = −J_NN (the √3 shell = NNN of Fig. 4) |
| DMI | ½ Σ_{m≠n} D^n_m·(s_m × s_n), +z for A→B→C counterclockwise; H_AB ∝ −(J_N + iD) | Kane–Mele ν with **D_pkg = −D**: fixed by matching the Hamiltonian, i.e. bands plus Berry curvature (3e-13) |
| constant diagonal | Eq. (19): H_AA = 0 (dropped) | bands = Eq. (18) + 4(J_N + J_NN)s (+ g μ_B H), checked to 4e-14. The Bose factors need it, and the paper uses "negative magnon energies" for the AF region. It does not enter C or κ_lim |
| field | Zeeman term, Eq. (4); not given for Figs. 3–11 | H = 0 (gapless Goldstone mode). **Reading** |
| spin length s | not stated in Sec. III | **s = 1**, fixed by Fig. 7: κ_lim(J_NN/J_N = 0.1) = 4.3318×10⁻¹¹ W/K against 4.33 (s = 1/2 gives 2.17; κ_lim ∝ s exactly) |
| Berry curvature | Eq. (11): Ω_j = i Σ ⟨i\|∇H\|j⟩ × ⟨j\|∇H\|i⟩/(ε_i − ε_j)² | Ω_pkg = **−4** Ω_Eq.(11): opposite sign convention, and a factor 4 from the length unit |
| κ_xy | Eq. (12), +k_B²T/((2π)²ħ) Σ∫c₂Ω, per layer, W/K | Eqs. (11)+(12) are the standard Matsumoto–Murakami κ with j = −κ∇T. Package: `responses.linear(...)["hall"]/cell_area × k_B·meV/ħ` (W/K per meV). Same sign as Eq. (12) for the same Hamiltonian, agreement 1e-15 |
| overall sign | Fig. 3: C = (1, 0, −1); Fig. 7: κ_lim(0.1) = +4.33 | Eqs. (11), (14), (18)–(22) as printed give C = (−1, 0, 1) and κ_lim = −4.33. The paper's numbers are the global flip (D → −D) of its printed formulas. Only flip-invariant quantities are compared with the paper: \|κ_lim\|, sign(κ_lim)·sign(C₁) in the Eq. (11) convention, ratios, zeros. The package's Chern numbers (standard convention) coincide with the paper's labels |
| gauge | Eqs. (18)–(22): Bloch phases of the lattice vectors only (periodic gauge) | the package includes the site positions. Local Ω differs between the two; C, κ(T) and κ_lim agree (1e-14, checked in the reference) |

**What is compared** (`run.py`, about 20–40 min on one core)

1. Structure: bands, Berry curvature, the constant; gap closings at Eq. (27) (K) and Eq. (28) (Γ) for
   D/J_N = 1/4 and 1; the Fig. 5 values (3 ∓ √3)/6; the nonlinear boundary on Γ–K at D = J_N (Fig. 5b: 0.82).
2. Chern numbers along D/J_N = 1/4 and D/J_N = 1 (N = 240): the sequence of Fig. 6(d), (1,0,−1) → (1,−2,1) →
   (3,−4,1) → (−3,2,1).
3. κ_xy(T), 2 K ≤ T ≤ 600 K, at J_N = 4 meV, D/J_N = 1/4, J_NN/J_N = 0.1, 0.3, 0.4, 387/800, 0.5, 0.75. This
   uses the documented interface (with the analytic dM/dT) and `linear_MM`, against Eq. (12). Also computed: the
   zeros, κ_lim (extrapolated) against Eq. (34), and the Fig. 7 / Fig. 11 numbers.

**Quick checks (local, reduced grids; `compare.py` on the smoke run: PASSED)**

- Bands 5e-14, curvature 3e-13, constant 4e-14, gap closings at Eqs. (27), (28) 2e-14, gauge independence 1e-14.
- Nonlinear boundary at D = J_N: J_NN/J_N = 0.81650 (gap 1e-12, at ζ = 0.858 on Γ–K); paper 0.82.
- Chern numbers: package = −Eq.(11) exactly. Phases along both cuts as in Fig. 6(d); the Fig. 7 points are
  0.1 → (1,0,−1), 387/800 → (1,−2,1), 0.75 → (−3,2,1).
- Package κ (both routes) = Eq. (12) to 1e-13 relative at every T (including 5 K). κ_lim: package = Eq. (34) to 1e-7.
- Paper numbers:

| quantity | paper | here |
|---|---|---|
| κ_lim(0.1) | 4.33 | 4.3318 (×10⁻¹¹ W/K) |
| κ_lim(0.75) / κ_lim(0.1) | −0.935 | −0.893 (differs by 4.5 %) |
| \|κ_lim(387/800)\| / κ_lim(0.1) | 0.0023 | 0.0050 (zero line of κ_lim at J_NN/J_N = 0.4821) |
| κ_lim(0.5) / κ_lim(0.1) | −0.049 | −0.052 (differs by 6 %) |
| T_s (J_NN/J_N = 1/2) | 113 K | 108.6 K (differs by 4 %) |
| sign of κ(60 K) vs κ_lim at 1/2 | opposite | opposite |

- Sign changes of κ(T): none at 0.1 and 0.75 (phases (1,0,−1), (−3,2,1)). At 387/800 and 0.5 (phase (1,−2,1))
  there are two each: 18.6 K and 376 K; 18.8 K and 108.6 K.

**Discrepancies**

1. **Overall sign** (see the table): the printed Eqs. (11), (18)–(22) give the opposite Chern numbers and κ_lim to
   the reported ones. Internally consistent otherwise: sign(κ_lim) = sign(C₁), as Eq. (35) says.
2. **Eq. (24) typo:** the J_NN term at K must carry e^{−2πi/3}, not e^{+2πi/3}. With the printed phase,
   Eqs. (25)–(26) do not reproduce the eigenvalues of Eqs. (18)–(22) at K (off by 7.8 meV for J_NN = 1.3 meV).
   With the corrected phase they agree to 3e-15, and Eq. (27) follows from the corrected x. Eq. (27) itself is
   right: the gap closes exactly there.
3. **κ_lim at J_NN/J_N = 0.75 and 0.5, and T_s, differ by 4–6 %**, while J_NN/J_N = 0.1 agrees to 4e-4. Two
   explanations were checked and ruled out:
   - k-mesh: the integrands are smooth, the values are converged at N = 50, and a 50×50 Gauss–Legendre mesh (the
     paper's 2500 points) gives the same;
   - gauge: no effect.
   Values at 387/800 and 0.5 sit on the steep part of κ_lim(J_NN), where a 0.1 % change in J_NN shifts them by
   this much; 0.75 is not explained. κ_lim(0.1) is sensitive to J_NN (4.70 at J_NN = 0), so the printed
   Hamiltonian, s = 1 and Eq. (34) are confirmed there.
4. **"Only (1,0,−1) and (−3,2,1) show conductivities with the same sign as κ_lim":** near the K boundary inside
   (1,0,−1) (J_NN/J_N = 0.4, D/J_N = 1/4), κ(T) changes sign at 11.9 K. Below that temperature
   |κ| ≤ 5e-6 max|κ|, invisible on the scale of the paper's figures. Likewise the extra zeros near 18–19 K in
   (1,−2,1) lie where |κ| ≤ 1.4e-3 max|κ|. Fig. 10 (T = 10 K, read from the figure only, not used as a test)
   puts the sign boundary near J_NN/J_N ≈ 0.5 at D/J_N = 1/4. Ours at 10 K is between 0.35 and 0.4: the sign there
   is set by the Goldstone region near Γ, where κ is tiny.

**Open issues.** The field is not stated for Figs. 3–11 (taken as 0). The low-T sign maps of Fig. 10 are images and
are not tested.
