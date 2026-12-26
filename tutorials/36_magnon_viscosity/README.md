# 36 · Viscosity of 2D magnon fluids

**Goal:** compute the full viscosity tensor η_ijkl of the thermal magnon gas of a 2D ferromagnet: which components
symmetry allows, the shear viscosity from magnon–magnon collisions, and the Hall (odd) viscosity of the topological
honeycomb magnet.

**Physics.**
* η is defined by ⟨T_ij⟩ = P δ_ij − η_ijkl ∂_k v_l, with the stress the strain generator of the site lattice,
  Π_ij = Σ_k ψ† k_j ∂_{k_i}H ψ (Bloch phases of the true site positions, the package's covariant derivative). In the τ
  basis (τ⁰ dilation, τ¹, τ² shears, τ³ rotation) the 16 components split into 10 even (dissipative) and 6 odd.
* Symmetry: Neumann's principle for unitary operations, η = R⊗⁴η, and the Onsager–Casimir relation for antiunitary
  ones, η_ijkl = RRRR η_klij. A hexagonal ferromagnet (class 6m′) has ζ_B, η, η_R and the odd η_H, η^A. The
  spin-only operation Θ = R_x(π)T, found by `qinetic.symmetry.spin_point_group`, removes every odd viscosity unless the
  DMI is nonzero.
* Collisions: two-magnon Born amplitude M = 2g[1 + ζ x₁·x₂], ζ = k_BT/2Sκ_z: anisotropy (contact) and exchange
  (Goldstone) scattering interfere. The linearized Uehling–Uhlenbeck equation is solved in a Galerkin basis
  x^k sin 2θ, giving η = η₀ F_η(z, ζ), η₀ = 2ħ³k_BT/mg² = c_L ħJSk_BT/a²κ_z². Here m and c_L = 4/9 come from the
  lowest band of the package's model.
* Relaxation-time approximation on the lattice band: η = τ β Σ n(1+n) (v_i p_j)(v_k p_l).
* Intrinsic Hall viscosity: the interband Kubo bubble of the lattice, equal to −Σ n_B Ω ε_ik k_j k_l. Skew
  scattering: the third-order T matrix gives the collisions a chirality, η_H^sk = −¼(D/JS)t³η₀[g₀ + (κ_z/J)g₁],
  with g₀ and g₁ computed here.

**References:**
* G. Sáez and R. E. Troncoso, *Viscosity of two-dimensional magnon fluids*, in preparation (main text "MT" and
  supplemental material "SM"; the conventions of `qinetic.engines.viscosity` follow it)
* J. E. Avron, R. Seiler and P. G. Zograf, PRL 75, 697 (1995); J. E. Avron, J. Stat. Phys. 92, 543 (1998)
* B. Bradlyn, M. Goldstein and N. Read, PRB 86, 245309 (2012)
* E. A. Uehling and G. E. Uhlenbeck, Phys. Rev. 43, 552 (1933)
* Y. Ferreiros and M. A. H. Vozmediano, PRB 97, 054404 (2018), the first magnon Hall viscosity (magnetoelastic,
  near the Dirac points)

## Run

```bash
qkt check tutorials/36_magnon_viscosity/input.toml                  # the model: bands, Chern numbers -1, +1
qkt symmetry tutorials/36_magnon_viscosity/input.toml -o results/tutorial_36
python tutorials/36_magnon_viscosity/check.py                       # ~2 min, writes the figure
```

## Input

`input.toml` holds the honeycomb ferromagnet of tutorials 01–02 with the parameters of the manuscript's Fig. 3: S = 1,
J = 1, κ_z = 0.02 J (`[anisotropy] K = -0.02`), next-nearest-neighbour DMI D = 0.1 J, B = 0. The viscosity is computed
in Python:

```python
from qinetic.engines import viscosity as V
g = QKTGrid(model, N=360)
V.rta_tensor(g, T, tau)                 # eta_ijkl (2,2,2,2), per unit area
V.intrinsic_tensor(g, T)                # interband Kubo bubble; V.intrinsic_tensor_berry: Berry-curvature form
V.isotropic_coefficients(eta)           # zeta_B, eta, eta_R, eta_x, eta_H, eta_A
V.allowed_components(symmetry.spin_point_group(model))      # free even/odd coefficients
G = V.MagnonGalerkin(z); G.F(zeta); G.G()                    # F_eta(z, zeta), G_eta(z)
V.shear_viscosity(T, J, S, kappa_z, B, c_L=4/9)              # eta(T, B)
V.SkewScattering().g(zeta)                                   # g_0, g_1 (dilute)
```

Conventions: the package writes H = Σ J S_i·S_j with J < 0, K (S^z)² and Kane–Mele DMI signs. The manuscript writes
−J S·S, −κ_z (S^z)² and Haldane signs. So J_ms = −J, κ_z = −K, D_ms = −D. The lowest band has Chern number
sgn D_ms = −1 here, and η_H has the sign of −D_ms.

![Magnon viscosity: F_eta(z, zeta), eta(T) and the Hall viscosity](../../docs/images/tutorial_36_magnon_viscosity.png)

(a) F_η(z, ζ) = η/η₀ for z → 0, 0.5 and 0.9, with the one-function bound (dotted) and the SM Table values (gray).
(b) η(T) for B = 0: full collision integral, anisotropy scattering only, RTA with the kinetic-estimate rate and the
exchange asymptote. The gray band is the manuscript's T* = 1.7–1.8 Sκ_z. (c) Intrinsic Hall viscosity (lattice Kubo
bubble, gray: closed form) and skew-scattering Hall viscosity. The dips are the sign changes of g₀ + (κ_z/J)g₁, and
the dilute formula is controlled only for z ≲ 0.5 (t ≲ 0.03 here).

## Comparison with the manuscript (`check.py`)

| quantity | Qinetic | manuscript |
|---|---|---|
| free coefficients, honeycomb FM (6m′) | 3 + 2 (ζ_B, η, η_R \| η_H, η^A) | 3 + 2, η^× = 0 |
| spin point group, D = 0 | 3 + 0 | Θ forbids odd η |
| counts for all 2D classes, general (symmetric) stress | as SM Table, except 6′ + T | see note 1 |
| m, c_L (honeycomb band) | 2/3JS, 0.444444 | 2/3JS, 4/9 |
| F_η(0⁺, 0) | 1.00001 | 1 (exact) |
| −dF_η/dz at z → 0 | 0.6252 | 5/8 |
| max F_η(0⁺, ζ), at ζ | 2.3003, 0.6296 | 2.300, 0.63 |
| F_η(0⁺, 1), F_η(0⁺, −1) | 1.67456, 0.20767 | 1.6745, 0.2077 (MT 0.21) |
| G_η(0⁺) | 0.65289 | 0.6529 |
| z = 0.5: F(0), F(1), F(−1), max F, G | 0.6546, 1.0966, 0.1707, 1.2325, 0.6616 | 0.6546, 1.0965, 0.1707, 1.232, 0.6616 |
| z = 0.9: same | 0.2766, 0.3511, 0.1081, 0.3715, 0.7189 | 0.2766, 0.3511, 0.1081, 0.372, 0.7189 |
| `eta0_check.py` (one-function bound) z = 0.01, 0.05, 0.1 | 0.99382, 0.96856, 0.93651 (Galerkin, ≥) | 0.99374, 0.96846, 0.93630 |
| `interference_check.py`: F(0⁺, 0.3), F(0⁺, 0.5), max F; ζ²F at ζ = 20 | 1.7442, 2.1974, 2.3003; 0.7073 | 1.7453, 2.1991, 2.302; 0.7073 |
| k_BT*/Sκ_z, maximum of η(T): dilute; B = 0; B = 0.02J | 1.750; 1.821; 1.741 | 1.75 (Fig. 2d); "1.7–1.8" |
| η(B = 0.1J)/η(0) − 1 at ζ = 0.2, 0.65, 3 | +7.0 %, +74.2 %, −0.66 % | +7 %, +74 %, −0.6 % |
| RTA η_xyxy/τ vs Ξ_η = mT²Li₂(z)/2π (t = 0.02) | 1.73472 × 10⁻⁵ | 1.73481 × 10⁻⁵ |
| intrinsic η_H: Kubo bubble / Berry form | 1 (10⁻¹⁴) | identity of the SM |
| intrinsic η_H, lattice / closed form at t = 0.01, 0.02, 0.05 | 1.035, 1.073, 1.201 | → 1; "+20 % at t = 0.05" |
| η^A + η_H (intrinsic) | 0 | η^A(0) = −η_H(0) |
| skew g₀, g₁ at ζ = 0, 0.63, 1, −1 | 1.0001, 1.0000; 3.784, 1.103; 5.796, 1.029; 0.6637, 0.1983 | 1, 1; 3.784, 1.103; 5.797, 1.029; 0.664, 0.198 |
| ζ²g₀, ζ²g₁ (ζ → ∞); zeros of g₀ | 1.842, 0.435; 0.207, 0.350 | 1.84, 0.43; 0.207, 0.350 |
| η_H^sk/η_H^(0), ζ = 0.65, 1, 2 (B = 0) | 7.8 × 10⁴, 8.3 × 10⁴, 1.2 × 10⁴ | 10⁴–10⁵ |
| thermal Berry weight C, t = 0.05, 0.12, 1 | −3.237 × 10⁻⁶, −5.441 × 10⁻⁵, −0.1274 | `ferreiros_C.py`: same |

**Notes.**
1. 6′ + T is generated by C₆ = (C₆T)·T and T, so it is the class 6 + T: 4 + 0 (2 + 0), as in the 3, 6 row of the
   same table. The SM prints 3 + 0 there. This is the only cell that differs.
2. The maximum of η(T) (η₀ ∝ T) is at ζ = 0.875, k_BT* = 1.75 Sκ_z, in the dilute limit. The maximum of F_η alone
   is at ζ = 0.63, i.e. k_BT ≈ 1.3 Sκ_z. That second value is the one the SM quotes as the "maximum" in its sections
   on the physical viscosity and the honeycomb shear viscosity. At B = 0 Bose statistics moves T* to 1.82 Sκ_z.
3. The intrinsic η_H of the lattice exceeds the low-t closed form by 1 + 3.5t + …, the "+20 % at t = 0.05" of the SM.
   The comparison with Ferreiros and Vozmediano uses the thermal weight of the Berry curvature, which is tiny at
   low T because thermal magnons sit near Γ, far from the Dirac points.
4. The Galerkin angular grid converges slowest (the k = 0 function e^{2iθ} is not smooth at x₃ = 0). The check uses
   80 angles for the dilute values.

## Try next

* `[field] Bz = 0.2`: the intrinsic part falls as e^{−B/k_BT}, while the skew part (dilute) does not change.
* Square lattice (`a1 = [1,0]`, `a2 = [0,1]`, one site, no DMI): class 4m′, c_L = 1. `V.rta_tensor` then shows
  (η₁ − η₂)/(η₁ + η₂) ≈ −0.11 t, and `V.allowed_components` gives 4 + 2 (magnetic group) or 4 + 0 (spin group).
