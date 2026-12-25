# Ghader (2021): magnon topology of AB-stacked honeycomb bilayers (FM and LAFM)

D. Ghader, *Insights on magnon topology and valley-polarization in 2D bilayer quantum magnets*, New J. Phys. **23**,
053022 (2021), doi:10.1088/1367-2630/abfa62, arXiv:2010.08621 (v4 used; BibTeX in `bib.txt`).

**Model** (their Eq. 1): H = −J Σ S·S − K Σ (S·γ)(S·γ) − J⊥ Σ S₁·S₂ + Σ D_mn (S_m × S_n)_z − Σ U_l S^z − 𝒜 Σ (S^z)²
on a honeycomb bilayer, with ferromagnetic layers that are parallel (FM) or antiparallel (LAFM). Easy-axis
anisotropy 𝒜 = 0.25 J. FM: inversion is broken by a layer potential ±U (electrostatic doping). LAFM: by a uniform
field U. Only the **AB stacking** is used (see *Not used* below).

**Reference** (`reference.py`, written independently of the package, in the paper's frame): the 8 × 8
momentum-space matrices H_FM^AB and H_AFM^AB of Supplementary Notes 1 and 2. They are σ₃·H_BdG (σ₃-pseudo-Hermitian
is checked), and their positive eigenvalues are the bands ε₁ < … < ε₄. The reference also implements the Methods:
lattice Chern numbers (FHS, Eqs. 2–5) and the Hall coefficient of Eq. (6).

**Package side** (`run.py`). Two models:
- `[layers]` with `stacking = "AB"` (model.toml), used for the LAFM and for the FM without U. The interlayer
  exchange uses `cutoff = 1.05` with `interlayer_distance = 1`. This keeps only the vertical B1–A2 bond, since the next
  interlayer pair is at 1.155. There is no decay key, so the coupling is constant.
- the same bilayer written as a 4-site cell (A1, B1, A2, B2) with explicit bond lists. This is needed for the FM with
  ±U, because `[layers]` copies per-site fields to every layer (see *Missing in the package*). Where both models apply
  they agree to 1e-14.

## How each convention was fixed

| quantity | paper | here |
|---|---|---|
| frame | lattice constant a = 1 (NNN distance); A→B links δ₁ = (0, 1/√3), δ₂,₃ = (∓1/2, −1/(2√3)) | the same frame: a1 = (1, 0), a2 = (1/2, √3/2), A = (0, 0), B = (0, 1/√3). No k map is needed |
| energies, S | axes K/J, U/JS | J = 1, S = 1 |
| intralayer exchange | −J S·S, J > 0 (FM layers) | `heisenberg` J_pkg = −1 |
| interlayer exchange | −J⊥ S₁·S₂ on the vertical B1–A2 bond; J⊥ > 0 for FM, J⊥ < 0 for LAFM | J_pkg = −J⊥ (by cutoff, or the explicit bond [1, 2, 0, 0]) |
| Kitaev | −K (S·γ̂)(S·γ̂). γ̂ has z-component 1/√3 and its in-plane part is ⟂ to the bond; the same for A and B | `exchange`, `frame = "kitaev"`, K_pkg = −K. For a collinear z order, `theta_z` is a global spin rotation about z, so it does not matter |
| DMI | D_mn S_m·S_n^D = D_mn (S_m × S_n)_z, sign "conventional"; f_D = +3√3 DS on A at p = (4π/3, 0) | `dmi` D_pkg = **−D** (Kane–Mele ν of the package). This is fixed by the nonreciprocal spectra with D and U: the other sign misses by 0.2 JS |
| U (FM) | −U_l S^z with U_l = +U (layer 1), −U (layer 2) | explicit model, Bz = [U, U, −U, −U] |
| U (LAFM) | field h = U ẑ; layer 2 reversed | `[field] Bz = U` (uniform) |
| anisotropy | −𝒜 (S^z)², classical (2𝒜S in c₁), 𝒜 = 0.25 J | `K = −0.25`, `quantum_anisotropy = false` |
| band order, Chern vector | [C₄, C₃, C₂, C₁] for ascending ε₁…ε₄ | package order (particles first, decreasing energy) is the same |
| sign of B, C | Eq. (2): U_x = ⟨ε(p+δp_x)\|ε(p)⟩ gives B = −2 Im⟨∂ₓu\|∂ᵧu⟩ | the package convention. No sign flip anywhere |
| metric in Eq. (2) | not stated (Euclidean as written) | σ₃ (bosonic). Chern numbers are the same either way. Curvature and κ_xy differ (see *Discrepancies*) |
| valleys ±K | colour code of Table 2 | +K = (4π/3, 0). This matches the LAFM figures (3c, 4a). In the FM Fig. 2b the manifolds sit at the opposite valley (a labelling difference only) |
| κ_xy | Eq. (6): per volume V, k_B = ħ = 1 | per unit area: the package per-cell value divided by the cell area √3/2 |
| figure points | region labels of Figs. 2b, 3c, 4a, 4b | (U, K) at the label positions, away from boundaries. Region IV of Fig. 4a is thin, so its point is the midpoint between the computed green and pink +K manifolds |

## Reading of the printed formulas (ambiguities)

- **FM off-diagonal blocks are swapped as printed.** F₁₂^AB couples (A1, B2) and (A1*, B2*), while the diagonal and
  the effective fields (Eqs. 2b, 2c) put the interlayer exchange on B1 and A2. Since F₂₁ = F₁₂ᵀ, we use the (B1, A2)
  entries. The printed version is not a spin-wave Hamiltonian: at 𝒜 = U = K = D = 0 its lowest band at Γ is 0.015
  instead of the Goldstone zero. Both versions are in `reference.fm_ab(..., printed=)`. The LAFM matrix is consistent
  and is used as printed.
- **Path of Fig. 2b:** the text gives 5π/34 < u < π/2, but Figs. 2e and 2f start at u = 0. We use 0 < u < π/2. The
  formula of the path of Fig. 4a does not reproduce the curve drawn, so it is not used.

## Outcome (quick checks, small grids; converged numbers in `results/report.json`)

- **Hamiltonians.** The package bands equal the paper's matrices to **5e-14** for 9 parameter sets (FM: K, D, K+U,
  K+U+D, D+U; LAFM: U, D+U, K+U, K+U+D), for both package models. The Berry curvature equals the Kubo formula on the
  paper's matrix pointwise (relative error 1e-10, set by finite differences). Band energies read from Fig. 2a
  (K = 2J, J⊥ = 0.3J) and Fig. 3a (J⊥ = −0.1J, U = 0.35JS) agree within 0.07.
- **Chern numbers.** All 24 stated or labelled points agree with the paper: the K, D and K+D models give [0,−2,0,2];
  Fig. 2b regions I–VI, including the trivial VI at the Fig. 2c and 2d parameters; Fig. 4a regions I–VII; Fig. 4b I,
  II; Fig. 3c I and III. They agree both from the package eigenvectors (FHS, N = 72) and from the reference. The
  package's own `analysis.chern_numbers` (a Kubo sum on the grid) also gives integers where the gaps are ≳ 0.06 JS
  (N = 400). It does not converge for the tiny ε₂–ε₃ gaps of Fig. 4a phases II–VI (gaps 0.003–0.03 JS).
- **Path of Fig. 2b.** The five gap closings fall at u = 0.429, 0.686, 1.129, 1.429, 1.543, against the dotted lines
  at 0.41, 0.686, 1.115, 1.43, 1.535 of Figs. 2e/2f. The phase sequence VI → V → IV → III → II → I and its Chern
  vectors match.
- **Fig. 3b, 3c.** The gapped region of the LAFM U model ends at U = 0.19 for |J⊥| = 0.4 (figure: about 0.18). The
  ±K manifolds of Fig. 3c (green = pink at D = 0.045, red, lower red, orange) agree within 0.002 in D.
- **Hall effect in trivial phases.** At the Fig. 2c parameters (U = 0.25JS, K = 0.58J, J⊥ = 0.2J, all C = 0),
  κ_xy ≈ −0.030 per area at high T. The ε₄ curvature peaks at ±K have opposite signs and unequal sizes (33 vs −21),
  as in Fig. 2c. The sign is negative, as in Fig. 2e, and in phase I as well. Package κ_xy(T) and Eq. (6) evaluated
  on the reference agree as the grids are refined (0.1 % at N = 144/384). The converged check is in compare.py.

## Discrepancies, with diagnosis

1. **The "UNPs" of the LAFM U model form a nodal loop.** For J⊥ = −0.1J and U = 0.35JS, ε₂ = ε₃ holds on a whole
   closed loop around ±K, with |p − K| between 0.381 and 0.430 (gap < 1e-8 in all 72 directions). This is the red
   contour of Fig. 3a; the crossings on K–Γ and M–K are the arrows. The paper speaks of tiny gaps on the contour that
   close only at points. Reason: without SOC, S^z is conserved, and ε₂ and ε₃ belong to opposite S^z sectors (checked
   from the eigenvectors), so they cross freely along a line (compare Owerre, Sci. Rep. 7, 6931 (2017), ref. 32 of
   the paper). A Kitaev term (K = 0.3J) opens the loop (minimal gap 3e-4 JS), so isolated nodal points are possible
   only in the models with SOC.
2. **Fig. 4a: the +K manifolds are about 0.1 higher in K than computed.** Pink (ε₃ = ε₄) and green (ε₁ = ε₂) cross
   at K = 1.75 for U → 0 and reach 1.84 / 1.66 at U = 0.45. The figure reads 1.86 and 1.93 / 1.76. Everything else
   in the figures agrees. Two diagnostic runs, not used in the tests, reproduce the figure lines: 𝒜 = 0.5J (instead of
   the stated 0.25J), or |J⊥| ≈ 0.33J. In the LAFM, 𝒜 is not a rigid shift of the bands, because of the
   anomalous terms (this contradicts the remark in the text). The topology of each labelled region is unaffected.
3. **Fig. 2d parameters (K = 0.2J): κ_xy is small but not zero.** The text says the standard conductivities vanish
   when the ±K peaks have equal size. We find peaks of 21.2 and −19.9 and κ_xy(0.2J)/κ_xy(0.58J) ≈ 0.12 ≈
   (0.2/0.58)², i.e. κ_xy ∝ K². It vanishes exactly only at K = 0.
4. **Magnitudes of κ_xy and α_xy in Figs. 2e/2f, 4c/4d are not compared.** The normalization (volume, per layer or
   per cell, units) and the "saturation" temperature are not stated. At the end of the Fig. 2b path (U = 0, K = 2.8J)
   we get κ_xy(T → ∞) ≈ −0.54 per area against −0.85 in Fig. 2e, and α_xy ≈ 0.09 against 0.23. The ratios differ
   (1.6 vs 2.5), so no single factor explains them. In addition, Eq. (2) with the Euclidean inner product, as written,
   changes κ_xy by 5–12 % relative to the σ₃ metric (Chern numbers unchanged). α_xy of Eq. (7) weights every band by
   one, a magnon-number Nernst coefficient. Magnon number is not conserved with Kitaev or LAFM pairing, and the
   package's "spin" observable is S^z, so α_xy is only evaluated in the reference.

## Not used

The monoclinic and R-3 matrices of the Supplementary Notes are not internally consistent as printed:
- R-3: F₁₂ = F₂₁ with complex entries, so the matrix is not σ₃-pseudo-Hermitian.
- monoclinic: the interlayer block couples A1 and B1 to both A2 and B2, while the diagonal carries 2J⊥S only on B1 and
  A2.

Rebuilding these stackings would need choices that are not in the paper (which sites are coupled, and the in-plane
offsets of length a/3). Their phase diagrams (Fig. 5) are therefore not benchmarked.

## Missing in the package (not modified)

- `[layers]`: per-layer values of site terms. `[field] Bz` (and anisotropy, onsite) given per monolayer site are
  copied to every layer, so the layer potential ±U of the FM cannot be written in `[layers]`. The workaround is the
  explicit 4-site cell. A key such as `[layers] field = [[...], [...]]` (one list per layer) would remove it.
- `[layers]`: explicit interlayer bond lists. Interlayer couplings are selected only by a 3D cutoff. Here a cutoff
  between 1.0 and 1.155 selects exactly the vertical bond, which was verified through the exact spectra.
- A lattice (FHS) Chern number from the eigenvectors. `analysis.chern_numbers` integrates the Kubo curvature, which
  needs N ≫ v/gap near small gaps. `run.package_fhs` computes the FHS number from the package's own eigenvectors.

## Files and running

`model.toml` (the LAFM U model of Fig. 3a as default; run.py sets each case), `reference.py`, `run.py` (converged run;
writes `results/data.npz`, `meta.json`), `compare.py` (figure `results/ghader2021.pdf` and `results/report.json`),
`quick_test.py` (11 tests, about 3 s: `PYTHONPATH=src pytest benchmarks/ghader2021_bilayers/quick_test.py`).
Cluster: `sbatch --array=0-0 benchmarks/cluster/bench.sbatch ghader2021_bilayers`. Cost is about 1 h on 12 cores and
memory below 8 GB. The largest grids are N = 400 for the package κ_xy and Kubo Chern numbers, N = 800 for the
reference κ_xy, N = 360 for the FHS Chern numbers, and N = 150 on 3 × 600 scan points.
