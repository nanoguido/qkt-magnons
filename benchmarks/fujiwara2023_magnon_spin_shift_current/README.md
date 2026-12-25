# Fujiwara, Kitamura and Morimoto (2023): magnon spin shift current from the electric field of light

K. Fujiwara, S. Kitamura and T. Morimoto, *Nonlinear spin current of photoexcited magnons in collinear
antiferromagnets*, PRB **107**, 064403 (2023), arXiv:2210.17099 (Sec. III.2.1, Eq. (33), Fig. 3). BibTeX: `bib.txt`
(the article number is the one quoted in the task; the arXiv text was used).

**What is compared.** The dc spin current J^z_x at second order in a linearly polarized ac **electric** field along
an alternating Néel chain, at T = 0. The field couples through the spin-induced (exchange-striction) polarization
of each bond, H' = Σ E_x Π_{x,i} S_i·S_{i+1} (their Eq. 29), and creates magnon pairs out of the Bogoliubov vacuum.

## How light couples, here and in the paper

| | qkt-magnons default (`[light]`) | Fujiwara et al. |
|---|---|---|
| field | in-plane E, Aharonov–Casher phase | in-plane E |
| vertex | K(k + A), A = λ E × ẑ (relativistic, λ = gμ_B/ħc²) | Π_k: a second exchange-like Bloch matrix, bonds Π_e, Π_o |
| field-dependent current | ∂²K, ∂³K | J₂ = ∂_k Π_k (their Eq. 17) |
| two-photon term | ∂²K | none (O(E²) dropped) |

The exchange-striction vertex fits the engine's generic hook: `run.py` builds the Bloch table of the bonds
Π_e = 0.9, Π_o = 1.1 with the package's own builder (same TOML, J → Π) and passes it as `model.light`
(`H1_hop` for the x component, `H2_hop = 0`). The engine then forms J₂ = ∂_kΠ_k itself. The package is not
modified.

## How each parameter was fixed

| quantity | paper | here |
|---|---|---|
| 2SJ, 2SδJ | Fig. 3: 1, 0.2 | S = 1/2, J_e = J − δJ = 0.8, J_o = J + δJ = 1.2 |
| 2SΠ, 2SδΠ | Fig. 3: 1, 0.1 | Π_e = 0.9, Π_o = 1.1 (vertex per unit field, e = 1) |
| geometry | chain, bond a_x = 1, 2-site cell | a1 = (2, 0), sites (0,0), (1,0); a2 = (0,1) carries no bond, so the current per unit length in y equals their per-chain value |
| S | only the products 2SJ, … are given | everything depends only on the products. Eq. (33) as printed has an explicit 2S and (ω/2S) next to bare J, δJ: this equals the product form only for 2S = 1, the reading taken (a misprint otherwise) |
| field amplitude | J = σ(0;ω,−ω) E(ω)E(−ω), with the (ω ↔ −ω) term inside σ (Eqs. 18, 19) | δH = E e^{−iωt} Π + c.c., \|pol\| = 1: J_pkg = σ. Confirmed by the identity below (no factor) |
| damping | δ in first-order denominators, 2δ in the second-order one (Eq. 19) | package γ in both. Compared with Eq. (19) at δ₂ = γ, and in the clean limit |
| temperature | T = 0 | T = 10⁻⁶ (gapless chain; the shifted grid avoids k = 0) |
| current | Ψ†∂_kH_kΨ (Eq. 17), the current of N_a − N_b | package spin current ½{Q, V}: the same operator (the signs agree) |

## Outcome

Quick checks (`quick_test.py`, ~6 s):

- **The package equals Eq. (19) of the paper to 10⁻¹² on the same k points**, at any damping, once the second-order
  damping is set equal to the first-order one (γ). This includes the sign, the normalization (J = σ|E|²) and the
  field-dependent current J₂. The injection part is below 10⁻¹⁰ (linear light, effective time reversal) and J_y = 0.
- Eq. (19) (reference.py, independent) tends to the closed form Eq. (33) as δ → 0 (linear extrapolation, 1 %).
- Selection rules (to 10⁻¹⁰): odd under (δJ, δΠ) → −(δJ, δΠ) (inversion); zero for δJ = δΠ = 0; **zero for
  Π ∝ J** (the vertex commutes with H: Eq. (33)'s factor (JδΠ − δJΠ)² is exact at any damping); zero for E ⊥ chain.
- δJ = 0, δΠ ≠ 0: Eq. (33) vanishes, but the vertex alone breaks inversion and Eq. (19) (and the package) keep an
  off-resonant term ∝ γ (checked: doubling γ doubles it).

Converged run (`run.py`, cluster): N = 1600, γ = 0.02, 0.01, 0.005, 48 frequencies in [0.05, 2.4], N = 1200 for
convergence; selection rules on N = 400; references on a 2·10⁵-point 1D grid. About 30 s per frequency and 3 GB per
worker on the N × N grid. `compare.py` writes `results/report.json` and `results/fujiwara2023.pdf`. A reduced
dry run (N = 240) ran end to end; its convergence checks fail as expected at that grid.

| check | criterion |
|---|---|
| package / Eq. (19) (δ₂ = γ), same k points, each γ | < 10⁻⁹ |
| package / Eq. (19), fine 1D reference, ω < ω_max − 0.1 | < 5·10⁻³ |
| γ → 0 extrapolation (2J(0.005) − J(0.01)) / Eq. (33), 0.2 < ω < ω_max − 0.15 | < 2·10⁻² |
| sign of J equals the sign of Eq. (33) | yes |
| injection / J_y | < 10⁻⁹ / < 10⁻¹² |
| N = 1200 vs 1600 | < 5·10⁻³ |
| selection rules (inversion, centrosymmetric, Π ∝ J, E ⊥ chain) | < 10⁻⁹ |
| Fig. 3(b) δ = 0.1: Eq. (23) with a Lorentzian δ-function stays within 40 % of Eq. (33) for ω < 1.5 and has its minimum at ω ≈ 1.9 (as the figure); Eq. (19) as printed deviates by more than 100 % | yes |

| paper | here |
|---|---|
| Eq. (33): σ(ω) = −δJ(JδΠ − δJΠ)²ω / ((J² − δJ²)²√(4(J² − δJ²) − ω²)) | package γ → 0 (pending cluster run; quick: Eq. (19) → Eq. (33) to 1 %) |
| Fig. 3(b), δ = 0: σ(1.9) ≈ −0.009, divergence at ω_max = 1.96 | Eq. (33): −0.0086 at 1.9; package at N = 200, γ = 0.02: −0.0082 |
| Fig. 3(b), δ = 0.1: peak ≈ −0.005 near ω ≈ 1.9, close to δ = 0 below 1.5 | reproduced by Eq. (23) broadened (−0.0053 at 1.9), **not** by Eq. (19) at δ = 0.1 (−0.013 at ω = 0.3, sign change near the edge) |
| Sec. V: σ_inj ≈ 3·10⁻²² C²/J, E = 10⁴ V/cm → J_s ≈ 3·10⁻¹⁴ J/cm² | the same arithmetic; detector chain (`photocurrent_detection`): (2e/ħ)J_s ≈ 9·10⁵ A/m², 23 times the spin current Vaidya et al. pumped into Pt (vaidya2020 case), ≈ 6 µV per mm of Pt if all of it reached the contact (not verified here: needs their 2D model, Fig. 4) |

Status: **agrees** (exact identity with Eq. (19); clean limit pending the cluster run).

## Findings on the paper

1. The finite-δ curves of Fig. 3(b) are not Eq. (19) at that δ. The principal-value terms that Eq. (22) discards
   (odd in k only for δ → 0) give an off-resonant contribution ∝ δ that dominates at low ω. At δ = 0.1, Eq. (19)
   is 30 times Eq. (33) at ω = 0.3. The figure agrees instead with the resonant formula, Eq. (23)/(25), with a
   Lorentzian-broadened δ-function. The statement "σ does not depend much on δ at small ω" holds for that
   prescription, not for Eq. (19).
2. Eq. (33) as printed is not homogeneous in S (explicit 2S and ω/2S with unscaled J); it is correct for 2S = 1.
3. The damping prescription (δ vs 2δ in the coherence denominator) changes the O(δ) term: the package uses a single γ.

## Not reproduced, and what the package would need

- **Fig. 4 (2D injection current, circular light)** and **Fig. 5 (M₂Mo₃O₈)**: same hook (two Π tables); Fig. 5 is 3D
  (k_z), and the package is 2D. Fig. 4 can be done with `run.py`'s builder extended to y bonds; it was not run here.
- **Rectangular grids**: `QKTGrid` takes one N for both directions; this 1D model wastes a factor N in memory and time.
  An (N_x, N_y) grid would make the converged run ~1000 times cheaper.
- **A TOML option** `[light] coupling = "striction"` with bond tables Π would make this case runnable from an input file.
