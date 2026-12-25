# Chern, Zhang and Kim (2021): thermal Hall sign structure of the in-plane polarized Kitaev magnet

L. E. Chern, E. Z. Zhang and Y. B. Kim, *Sign Structure of Thermal Hall Conductivity and Topological Magnons for
In-Plane Field Polarized Kitaev Magnets*, PRL **126**, 147201 (2021), arXiv:2008.12788 (v1, read here).
Follow-up: E. Z. Zhang, L. E. Chern and Y. B. Kim, PRB **103**, 174402 (2021), arXiv:2102.00014.

**Model** (their main text): H = Σ_λ Σ_⟨ij⟩∈λ S_iᵀ H_λ S_j − Σ_i h·S_i, with
H_z = [[0, Γ, Γ′], [Γ, 0, Γ′], [Γ′, Γ′, K]] (cyclic for x, y bonds), spin components in the cubic frame. S = 1/2,
K = −1, (Γ, Γ′) = (0.2, −0.02) (set 1) and (0.4, −0.04) (set 2). The field lies in the honeycomb plane and polarizes
the spins along it (linear spin waves about the uniform state, their Eqs. 1, S1–S3).

**Reference** (`reference.py`). Their linear spin-wave Hamiltonian, Eq. (S3) with the rotation of Eq. (1), coded
independently of the package: bands, Berry curvature (sum over states, equivalent to their Eq. 4), Chern numbers
(plaquette fluxes), κ_xy of their Eq. (2) per layer. Also the digitized curves of their Fig. 2(a, b), the numbers of
the text, and Tables I–II of the follow-up (classical canted state for a tilted field).

## How each convention was fixed

| quantity | paper | here |
|---|---|---|
| spin | S = 1/2 in LSWT | `S = 0.5` |
| energy unit | K = −1, \|K\| = 80 K for the T axis | K = −1; T(K) / 80 in the code |
| exchange | H_λ above, cubic components | `frame = "kitaev"`, `K`, `Gamma`, `Gamma_p` with the same signs (package: K S^γS^γ + Γ(S^αS^β + S^βS^α) + Γ′(...), identical matrices) |
| cubic frame | Fig. 1 and Eq. (1): a = [11−2], b = [−110], c = [111] (bars illegible in the text; fixed by {θ, φ} = {arccos(−√(2/3)), π/4} for +a and {π/2, 3π/4} for b) | `theta_z = 180`: crystal x = a, y = b, z = c exactly (checked to 1e-16, `quick_test.py`) |
| bonds | z bond ∥ b (a ⊥ z bond), δ_x = −a₂, δ_y = a₁ − a₂, δ_z = 0 (S9); a₁ = a x̂ along a | honeycomb preset, a₁ = √3 x̂, z bonds along y = b; the package assigns the bond type from the cubic axes (bond ⊥ projection of e_γ), which gives the same assignment |
| lattice constant | a (cell vector) | nearest-neighbour distance 1, a = √3 |
| field | −h·S, h in energy units, legends h/S\|K\| | `B = h` with h = x S\|K\| (x = legend value): x = 0.2 → B = 0.1 |
| field direction | a, −a, b | angle φ from a towards b: B = h(cos φ, sin φ, 0) |
| κ | κ_xy = −(k_B²T/ħV) Σ c₂ Ω (Eq. 2), heat along a, gradient along b; κ^2D = κ_xy d | `responses.linear(...)["hall"] / cell_area` = κ^2D (j = −κ∇T, same sign convention); shown as κ^2D/T in (π/6) k_B²/ħ, their right axes (0.5 ↔ 0.827 mW/K²m with d = 5.72 Å) |
| Berry curvature | Ω_n = i[σ₃∂ₓT†σ₃∂_yT − (x↔y)]_nn | package `band_curvature`, same sign (lower band C = −1 for +a in both) |

Two features of Eq. (S3) as printed matter for magnitudes (not for signs, zeros or Chern numbers):

1. **Zeeman entry.** (S3b) has A_k = h·1 + Σ_λ[...] in the normalization where the Ising entry is −h̃₃₃ and the
   hopping (h̃₁₁ + h̃₂₂)/2 (H/S = Σ Ψ†DΨ). Expanding −h S̃ᶻ = h n − hS gives h/S there, so (S3) as printed applies a
   field S·h. The classical canting of the follow-up (Tables I–II) is reproduced with the physical field h = x S|K|
   (to 5e-7), so x is the physical h/S|K|.
2. **Phases.** (S3) uses e^{ik·δ_λ} with the cell displacements δ_λ (both sites of the cell at one point). The
   spectrum is the same, but the Berry curvature at given k is not, and neither is κ_xy (only Chern numbers are
   invariant). With cell phases κ_xy depends on which two sites form the cell (27 % apart for the two choices at
   10 K, `cell` vs `cell_x`), so they are a choice and not physics; the package keeps the positions (phases e^{ik·d_ij}),
   and its κ_xy is the same for both cells to 1e-16.

## What is compared

| claim of the paper | here |
|---|---|
| Theorem 1: κ(−a) = −κ(+a) | to 1e-14 (both sets); also κ(φ + 180°) = −κ(φ) for every in-plane angle (PRB 103, 174402, Theorem 1) |
| Theorem 2: κ(b) = 0 | to the k-grid error |
| Chern numbers ∓1 (lower), ±1 (upper) for ±a | (−1, +1) and (+1, −1), both sets, package and reference |
| b: "topologically trivial, zero Chern numbers" | the two bands **touch** at two points (±k_x, k_y) (gap 1e-15), so band Chern numbers are not defined; the Berry curvature is odd in k_x, the integral vanishes |
| κ(+a) > 0 for K < 0, Γ > 0 (Fig. 2a) | yes, set 1, all T ≥ 2 K (sign fixed only after the frame and κ conventions above) |
| angle dependence (not in the paper; follows from C₃, C₂ about b and field reversal) | κ(φ + 60°) = −κ(φ), κ(−φ) = κ(φ), zeros for fields along the bonds (φ = 30° + 60°n) |
| Fig. 2(a): κ^2D/T peaks at ≈ 0.25 (π/6)k_B²/ħ (text: "about 0.25") | physical value 0.187 at 15 K, i.e. **0.73 × Fig. 2(a)** on the plateau; Eq. (S3) as printed (cell phases + Zeeman entry h) gives their curve to 0.0035 (digitizing error 0.003) at every T |
| Fig. 2(b), set 2, h/S\|K\| = 0.4: κ > 0, peak ≈ 0.060 at 12–13 K | **not reproduced**: physical κ(+a) is negative below ≈ 11 K and +0.01 at 20 K; Eq. (S3) as printed gives −0.009 at 6 K and 0.047 at 12 K. Unexplained (see below) |
| PRB 103, 174402, Tables I, II (canted state, field 60° from c) | relaxed state of the package to 5e-7 |

**Package against the reference.** Bands to 4e-15 and Berry curvature to 2e-9 (finite-difference vertices in the
reference) at fields +a, −a, b, set 2 and a generic angle; κ^2D/T to the grid error.

**Quick checks** (`quick_test.py`, N ≤ 60, about one second): frame, bands and curvature, Chern numbers, Theorems 1
and 2, angle rules, cell independence, package = reference κ (1 %), Eq. (S3) as printed vs Fig. 2(a), Table I.
Values at N = 48–60: κ^2D/T(+a, set 1) = 0.154 (10 K) and 0.187 (15 K), physical; 0.225 and 0.257 for (S3) as printed;
digitized Fig. 2(a): 0.224 and 0.258.

## Discrepancies and diagnosis

* **Set 1 magnitude (Fig. 2a, c).** The package value is 0.73 of their curve. Their curve follows exactly from their
  Eq. (S3) as printed, i.e. with cell phases (Berry curvature of a gauge that depends on the choice of cell) and the
  field reduced by S = 1/2. Both are corrected here; signs, zeros, Chern numbers and the theorems do not depend on
  them. The checks in `compare.py` lock this diagnosis (literal (S3) = Fig. 2(a); physical / Fig. 2(a) = 0.73).
* **Set 2 (Fig. 2b, d).** Neither reading reproduces their curve. A diagnostic scan (phases cell/bond, field factor
  1/2, 1, 2, energy factor 1/2, 1, 2; also Γ′ and h) finds no reading that fits set 2 and set 1 together (the
  closest for set 2 alone, cell phases with halved energies, contradicts set 1); nothing is fitted. In the physical
  calculation the two magnon bands of set 2 come within ≈ 0.01|K| of each other, κ results from a near
  cancellation, and κ(+a) changes sign at ≈ 11 K. The sign relations (Theorems 1, 2, angle rules) and Chern numbers
  hold for set 2 as well. Open: their set-2 curve.

## Running

`run.py` (cluster, about 1.5 h on one core): frame; bands and curvature; Chern numbers (N = 300 / 600); band touching
for b; κ^2D/T(T) for 1–20 K at the fields of Fig. 2 (+a, −a, b, both sets) with a second grid for convergence; the
reference in both readings; κ^2D/T versus the in-plane angle (48 angles, 5/10/15 K, h/S|K| = 0.3 and 0.6); Tables
I–II; cell independence. Grids: N = 300/200 (set 1) and 600/400 (set 2, nearly touching bands). Then
`compare.py` writes `results/report.json` and `results/chern2021.pdf`. Expected: all acceptance checks pass; the
case is `differs` for the Fig. 2 magnitudes (explained for set 1, open for set 2). `BENCH_QUICK=1 python run.py`
runs the script on coarse grids (smoke test only).

**Not in the package** (nothing needed for this case): none. The model is expressed with `frame = "kitaev"`,
`theta_z = 180`, a field vector and given spin directions (`relax = true` for the tilted field).

**Band and Berry-curvature maps (their Fig. 3).** Reproduced in their frame (`benchmarks/report/paper_maps.py`,
field h/S|K| = 0.2 assumed, as in their Fig. 2): the curvature peaks at the zone corners with the signs of the
figure for +a and -a. The values of the colour bar labelled ε/S|K| match ε/|K| of the LSWT bands (a factor S = 1/2).
