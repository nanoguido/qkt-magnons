# 33 · Collisions between species: electron–magnon, magnon–phonon, magnon drag

**Goal:** scatter one species off another with the Fermi golden rule, get mode-resolved lifetimes, and solve the
coupled two-species Boltzmann equation, so that one species drags the other.

**Physics.**
* A carrier (electron or magnon) absorbs or emits one boson (magnon or phonon):
  H_int = N^{-1/2} Σ g(k, q) γ†_{k+q} γ_k β_q + h.c. The coupling model supplies the vertex g:
  * **s-d exchange** −J_sd S·s: an up electron absorbs a magnon and flips down, |g|² = J_sd² S/2;
  * **exchange striction** J(r) = J + J′(r − a): one-phonon scattering that conserves the magnon number.
* Rates are W = (2π/N)|g|² δ(E_f − E_i − ω). The δ is a Gaussian whose width follows the grid step (adaptive
  smearing, Yates et al. 2007). The Bose/Fermi factors are evaluated on shell, so detailed balance holds exactly.
* Linearized operator C = Σ P e eᵀ. It is symmetric and positive semidefinite (H theorem). It conserves particle
  number, S^z and crystal momentum exactly for normal processes. Energy is conserved up to the width, and the error
  falls as width².
* Drag: each species also has its own intrinsic relaxation time τ. The Onsager matrix is
  L = B·C_tot⁻¹·B/(N A_c T), so the magnon-drag thermopower equals the drag Peltier coefficient divided by T.

**References:** Ziman, *Electrons and Phonons* (1960), Ch. 7; Allen, PRB **17**, 3725 (1978); Kasuya, Prog. Theor.
Phys. **16**, 45 (1956); Streib, Vidal-Silva, Shen and Bauer, PRB **99**, 184442 (2019); Rückriegel, Kopietz,
Bozhko, Serga and Hillebrands, PRB **89**, 184413 (2014); Yates, Wang, Vanderbilt and Souza, PRB **75**, 195121 (2007).

## Run

```bash
qkt check tutorials/33_interspecies_collisions/input.toml
qkt bands tutorials/33_interspecies_collisions/input.toml -o results/tutorial_33
python tutorials/33_interspecies_collisions/check.py results/tutorial_33      # about 2-3 min
```

## Input

`input.toml` defines the magnet: a square ferromagnet with S = 1, D = |J|S = 0.2 and a gap Bz = 0.02.
`check.py` builds the two partners with the Python API, because there are no TOML tables for them yet:

| partner | model | coupling |
|---|---|---|
| electrons | `build_quadratic`, t = 1, μ = −3, spin split J_sd S | `vertices.sd_exchange(el, mag, J_sd=0.05, S)` |
| phonons | `build_phonons`, k_L = 0.04, k_T = 0.01 (c_L = 0.2, c_T = 0.1) | `vertices.exchange_striction(mag, ph, dJ=0.5, S, bonds)` |

```python
from qinetic.engines import interspecies as IS
B = IS.Bands(mag, 1000)                                    # bosons: unshifted grid
IS.carrier_rate_at(el, k, band, B, vertex, T, sigma=1e-4, adaptive=0.5)    # 1/tau of one mode, any k
coll = IS.Interspecies(IS.Bands(el, 32, shift=0.5), IS.Bands(mag, 32), vertex, sigma=0.02, adaptive=0.5)
coll.rates(T); coll.operator(T)                            # all mode rates; the linearized operator
IS.coupled_response(coll, T, tau_e, tau_m, charges)        # Onsager matrix with drag
```

![Rates against the reference quadrature](../../docs/images/tutorial_33_interspecies.png)

Left: the s-d spin-flip rate of an up electron at k_F. Grid points (Qinetic) are compared with the exact-δ quadrature
and with the quasi-elastic closed form, which is activated below the gap and linear in T above it. Right: the
magnon–phonon rate of a magnon faster than sound. At T → 0 it is spontaneous Cherenkov emission, and it then grows
with the equipartition slope.

## Comparison (`check.py`)

The reference quadrature integrates the same golden-rule expression with an exact δ: the energy shell is found by
root finding. Its dispersions and vertices are written independently of the package.

| quantity | Qinetic | reference |
|---|---|---|
| e–m 1/τ at k_F, T = 0.004 … 0.04 | 3.793e-7 … 1.421e-4 | quadrature 3.783e-7 … 1.419e-4 (≤ 0.3 %) |
| quadrature vs closed form (J_sd²S/2πv_F)√(πT/D) Σ e^{−(2j+1)Δ/T}/√(2j+1) | — | 1.7 % (T = 0.004), 0.4 % (T = 0.04) |
| activation energy, T ≪ Δ | 0.02006 | Δ = 0.02 |
| m–p 1/τ, k = 0.8, T → 0 (Cherenkov) | 0.03618 | 0.03622 |
| m–p 1/τ, T = 0.02 … 0.2 | 0.0464 … 0.4996 | 0.0466 … 0.5016 (≤ 0.6 %) |
| m–p (1/τ)/T at T = 2 | 2.919 | classical limit 2.934 |
| magnon slower than sound, 1/τ(T → 0) | 4e-7 of the fast one, ∝ dq² | 0 (no Cherenkov) |
| C symmetric, min eigenvalue | 0, −2e-18 | H theorem |
| C·x for number, S^z, momentum | ≤ 1e-15 | 0 |
| energy residual, grid 32 → 64 | ratio 0.28 | width² → 0.25 |
| drag L^{e,Q_m} vs L^{Q_m,e} | equal to 1e-16 | Onsager |
| drag vs weak-coupling −τ_eτ_m V_e·C_em·V_m/(N A_c T) | −3.551e-5 | −3.558e-5 |
| drag with τ_m → 0; ratio for τ_m/10 | 0; 0.1000 | 0; 0.1 |

The magnon-drag thermopower on the 32² grid at T = 0.1 is printed: about −1.2e-4 k_B/e. It is a demonstration
value and is not converged in the grid.

## Limits and next steps

* Carriers must be number-conserving bands (electrons, ferromagnetic magnons). Bogoliubov carriers (antiferromagnetic
  magnons) and two-magnon (S^z s^z) vertices are not implemented yet.
* Only three-particle processes (one boson absorbed or emitted) are included. The partner species are not yet TOML
  tables.
