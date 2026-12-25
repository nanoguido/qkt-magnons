# Ishizuka and Sato (2019): photogalvanic (shift) spin current of magnons

H. Ishizuka and M. Sato, *Theory for shift current of bosons: Photogalvanic spin current in ferrimagnetic and
antiferromagnetic insulators*, PRB **100**, 224411 (2019), arXiv:1907.02734 (Sec. III, Fig. 2a). Companion paper,
for spinons: PRL **122**, 197702 (2019), arXiv:1811.11515. BibTeX: `bib.txt`.

**What is compared.** The dc spin current J^z_x(ω) at second order in a linearly polarized ac magnetic field that
is *parallel* to the Néel moments. The system is a dimerized two-sublattice chain at T = 0. The field creates
magnon pairs out of the Bogoliubov vacuum. No thermal magnons are involved.

**Model** (their Eqs. 11c–11d): H1D = Σ J(1+δ) S_A(r)·S_B(r) + J(1−δ) S_A(r+x̂)·S_B(r) − (D+D_s)(S^z_A)² −
(D−D_s)(S^z_B)² − h(g_A S^z_A + g_B S^z_B). The light couples as H_Z = −(h_ω e^{iωt} + c.c.) Σ (g_A S^z_A + g_B S^z_B).

## How light couples, here and in the paper

| | qkt-magnons (default, `[light]` in TOML) | Ishizuka–Sato |
|---|---|---|
| field | in-plane **electric** field E | ac **magnetic** field h ∥ z (the ordered moments) |
| vertex | Aharonov–Casher phase, A = λ E × ẑ. For collinear orders this is minimal coupling K(k+A): one-photon vertex V = ∂_k K, two-photon vertex ∂²K, and a field-dependent current | Zeeman, staggered by g_A ≠ g_B: B = diag(g_A, −g_B), the same at every k, with no two-photon term |
| pair creation | through the k-dependence of K | through the staggered g only: g_A = g_B couples to the conserved total S^z, so the response is zero |

The two couplings are different, and the TOML `[light]` section cannot express the Zeeman one. The engine's light
vertex is generic, though: `optics.photocurrent` takes its one-photon and two-photon vertices from `model.light`
(Bloch tables `H1_hop`, `H2_hop`). `run.py` puts the Zeeman vertex there: H1 = diag(g_i s_i) = diag(g_A, −g_B) in
the reduced basis (a_A, b†_B), H2 = 0. Because H1 is on-site, its k-derivative and the field-dependent current
vanish, so the engine's "vertex" part is exactly 0. The package itself is not modified. The polarization component
used is `pol = (1, 0)`. A unit amplitude means δH(t) = 2 cos(ωt) H1, which is the paper's H_Z with |h_ω| = 1.

## How each parameter was fixed

| quantity | paper | here |
|---|---|---|
| J, δ, S_A, S_B, g_A, g_B | Fig. 2: J = 1, δ = 1/4, S_A = S_B = 1, g_A = 1, g_B = 1/2 | same. Bonds: A(r)–B(r) = J(1+δ) = 1.25, B(r)–A(r+x̂) = J(1−δ) = 0.75 |
| h₊, h₋ | h₊ = 1/100, h₋ = 0 (Eq. 17) | h = 0, D_s = 0, D = h₊/(S_A+S_B−1) = 0.01. The package's K(S^z)² with `quantum_anisotropy` gives −K(2S−1)n, so K = −D = −0.01 on both sites |
| geometry | chain along x, cell 1, B at r + x̂/2 (Fourier phase e^{ik(r+x̂/2)}) | a1 = (1,0), sites (0,0), (½,0); a2 = (0,1) carries no bonds. Per unit length in y, the 2D current equals their per-chain quantity |
| Σ_k | Eq. (10) has no normalization | read as ∫dk/2π per cell. Checked by the exact identity below |
| field amplitude | H' = −(h_ω e^{iωt} + h.c.)B, σ defined by Eq. (4) | δK = A e^{−iωt} + A† e^{iωt}, \|pol\| = 1, so \|h_ω\| = 1. From Eq. (4): **J_dc = 2π\|h\|²[σ(0;ω,−ω) + σ(0;−ω,ω)] = 4π Re σ** |
| g μ_B | absorbed in g_A, g_B (h in energy units) | same. H1 = diag(g_A, −g_B) |
| damping | i/(2τ) in every denominator of Eqs. (5), (10) | package γ = 1/(2τ), the same in the first-order and the coherence denominators. Their Gilbert form τ_k = 1/(α₀ε_β(k)) (Fig. 2b) is not used: γ is constant here |
| temperature | T = 0 | T = 10⁻³ (pair gap ω_c1 = 0.40, so occupations are below e^{−200}) |
| current | S^z current, Eq. (12) → Eq. (24) | package spin current (1/2){Q, V}, Q = ηS_z, i.e. −∂_kH in the reduced basis (a magnon on A carries −1) |
| sign | conventions inside the paper are not consistent (see below) | the sign is compared only with the corrected formula. The sign *structure* (whether J changes sign) does not depend on convention |

## Findings on the paper's formulas (reference.py, all checked numerically)

1. **The off-diagonal element of Eq. (24) is not the current operator.** For nearest-neighbour bonds, the current
   of Eq. (12) is, as an operator, ∝ Σ ψ† ∂_kH(k) ψ (position-including gauge). Its Bogoliubov transform with the
   paper's own Eqs. (15), (18), (19) reproduces the diagonal of Eq. (24) to 10⁻¹⁰. The off-diagonal element is
   J√(S_AS_B)[cosh2Θ(sin(k/2) cosΦ + δ cos(k/2) sinΦ) + i(sin(k/2) sinΦ − δ cos(k/2) cosΦ)]. That is Eq. (24)
   with δ → −δ in its off-diagonal element. The printed element is off by up to 0.5 J. (Side remark: the bond
   ordering S_B × S_A in Eq. (12) gives +∂_kH, while the diagonal of Eq. (24) is −∂_kH, the physical S^z current.
   So the overall sign convention in the paper is not consistent either.)
2. **Eq. (25) as printed contains misprints.** Its square root is real for 0 < ω < 3.51, not on
   [ω_c1, ω_c2] = [0.400, 3.894]. If we
   write (ω/2)² for (ω/4)², J(S_A+S_B) for J(S_AS_B), and use the numerator (ω² − 4h₀² + 8J²S_AS_B(1+δ²)), it
   equals Eq. (10) evaluated with Eq. (24) *as printed*, to 10⁻¹³ (`eq25_misprints_fixed`). Its edge limits are
   Eqs. (28)–(29) exactly, signs included. So Eqs. (25), (28), (29) and Fig. 2(a) all rest on the printed Eq. (24).
3. **With the corrected element,** Im X = 4(g_A−g_B)²J²δS_AS_B h₀/ω² on resonance. This has a single sign, and
       Re σ = (g_A−g_B)² δ h₀ J² S_AS_B / (π ω² √(4J⁴S_A²S_B²(1−δ²)² − [(ω/2)² + 2J²S_AS_B(1+δ²) − h₀²]²)).
   This result has **no sign change** in the two-magnon band. The paper states the opposite (after Eq. 29: "The
   sign of the conductivity is the opposite of that in the lower frequency regime"). Its edge limits have exactly
   the magnitudes of Eqs. (28) and (29). Only the sign at the upper edge differs. The other statements survive:
   1/√δω divergences at both edges, odd in δ, even in g_A − g_B, zero for g_A = g_B, independent of h₋, and τ⁰
   (shift-type).

## Outcome

Quick checks (`quick_test.py`, under 1 s):

- **The package reproduces 4π × Eq. (10) with the corrected current element to machine precision (≈10⁻¹³)** at
  any damping, when both are evaluated on the same k points. This holds for γ = 0.1 and 0.2 at ω = 0.3 … 4.2, and
  at γ = 0.01 … 0.04 on coarse grids. So the package's density-matrix result and the paper's Kraut–von Baltz
  formula (A5)/(A9) are the same expression here, including the damping prescription and the 4π of Eq. (4). The
  injection part is below 10⁻¹² and the vertex part is exactly 0.
- The selection rules hold to 10⁻¹³: odd in δ, even under g_A ↔ g_B, zero for g_A = g_B and for δ = 0, and
  unchanged by D_s = 0.05 (h₋ ≠ 0).
- The package J is positive across the band, so it does not show the paper's sign reversal (finding 3).

Converged run (`run.py`, cluster): N = 1600 (k_x step 0.0039), γ = 0.04, 0.02, 0.01, 85 frequencies in [0.2, 4.4],
plus N = 1200 at γ = 0.01 for convergence. The 1D grid error of Eq. (10) at N = 1600 is below 2·10⁻⁴ (γ = 0.01).
Cost is about 30 s and 3 GB per frequency per worker, so roughly 40 min on 4 workers (`WORKERS = 4`; memory
limits the count). `compare.py` writes `results/report.json` and `results/ishizuka2019.pdf`. Acceptance:

| check | criterion |
|---|---|
| package / (4π Eq. 10, corrected), same k points, each γ | < 10⁻⁹ |
| package / (4π Eq. 10, corrected), fine 1D reference, each γ | < 2·10⁻³ |
| γ → 0 extrapolation (2J(0.01) − J(0.02)) vs closed form, ω_c1+0.2 < ω < ω_c2−0.2 | < 5·10⁻³ |
| damping insensitivity J(0.04)/J(0.01) in the band interior | < 6 % |
| injection / vertex / J_y | < 10⁻⁹ / = 0 / < 10⁻¹⁰ |
| J above the band (ω ≥ ω_c2 + 0.3) | < 10⁻³ of J(0.6) |
| N = 1200 vs 1600 | < 3·10⁻³ |
| selection rules | < 10⁻⁸ |
| sign changes in the band, package and corrected formula | 0 (the paper's printed formula: 1) |
| reading of the paper: Eq. 25 (misprints fixed) = Eq. 10 + Eq. 24 printed; corrected element = −T†∂_kH T; edge limits = \|Eqs. 28, 29\| | < 10⁻¹⁰, < 10⁻⁸, < 10⁻³ |

Status: **differs (explained)**. The package agrees exactly with the paper's general formula, Eq. (10). It
disagrees with the paper's closed form, Eq. (25), and with Fig. 2(a) in the sign structure. The cause is the
current matrix element in Eq. (24), not the package.

## Not reproduced, and what the package would need

- **PRL 122, 197702 (spinon chains)**: the spinons are Jordan–Wigner *fermions*, and the couplings are inverse DM,
  staggered Zeeman and magnetostriction. The vertices fit the `model.light` hook: the Zeeman term is on-site, and
  the other two are bond (hopping) tables. Two things are missing. (i) `optics.photocurrent` and `optics.absorption`
  use `bose(g.L, T)` directly and should use the statistics of the model (`g.occ`, Fermi–Dirac for
  `stat = "fermi"`), with nambu = 1. (ii) A builder for fermionic quadratic models: `build_quadratic` raises for
  `statistics = "fermi"`.
- **This paper, Sec. IV (3D coupled chains, Eq. 33)**: the k·p result needs a 3D Brillouin zone. The package is 2D.
  A 2D version (J_⊥ along y only) would test the same mechanism but has a different density of states.
- **Gilbert damping τ_k = 1/(α₀ ε_β(k)) (Fig. 2b)**: `photocurrent` takes a scalar γ. In practice a k-dependent
  array of shape (N, N, 1, 1) broadcasts through the code, but this is not a documented interface.
- **Selecting the Zeeman coupling from TOML**: a `[light] coupling = "zeeman_z"` option with per-site g factors
  (vertex diag(g_i s_i), no two-photon term) would make this case runnable from an input file.
- Fujiwara, Kitamura and Morimoto (arXiv:2210.17099) use an electric-field coupling through the spin-induced
  polarization P·E, which is bilinear in the magnons. It also fits the `model.light` hook as a bond table, but it
  has not been done here.
