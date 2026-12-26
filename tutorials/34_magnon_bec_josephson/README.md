# 34 · Magnon Bose–Einstein condensation and magnon Josephson effects

**Goal:** pump magnons into a ferromagnet, see when they condense (and why a strictly 2D film does not), then couple
two condensates through a weak link and watch the Josephson effects.

**Physics.** A pumped magnon gas thermalizes fast, so its occupations are Bose functions with a chemical potential
μ < E_min (Demokritov et al. 2006). `qinetic.analysis.bec` sums them over the model's bands on a k grid:
* **2D:** near a parabolic minimum **n = −(mT/2π) ln(1 − e^{(μ−E_min)/T})**. It diverges as μ → E_min, so there is
  no BEC at T > 0. On a finite N × N grid the critical density grows as (mT/π) ln N and the condensate fraction
  goes to zero.
* **3D** (periodic stacking ε_z = 2J_zS(1 − cos k_z)): **n_c = ζ(3/2)(T/2π)^{3/2}√(m_x m_y m_z)** is finite. Above it,
  the extra magnons go into the lowest mode, n₀ = n − n_c. A film of L layers ([layers]) has subbands
  2J_zS(1 − cos nπ/L) and approaches the 3D gas as 1/L.
* Exact lattice reference: n = Σ_l e^{−lδ/T}[e^{−a}I₀(a)]²…, with a = 2|J|S l/T (Bessel series of LSWT).

Two condensates and a weak link (two-mode Gross–Pitaevskii model, Smerzi et al. 1997). The parameters come from the
lattice: K is half the splitting of the two lowest states of the junction, and U_j = U Σ|φ_j|⁴ with
**U = 2K_a** (the quartic part of K_a(S^z)², S^z = S − n). With Λ = UN_T/2K:
* **dc:** I = I_c sin Δφ, with I_c = 2K√(N₁N₂)/ħ (a spin current ħI).
* **plasma oscillations:** ω_p = 2K√(1 + Λ).
* **self-trapping:** for Λ > Λ_c = [1 + √(1 − z₀²) cos φ₀]/(z₀²/2).
* **ac:** ω_J = √(Δμ² + 4K²) ≈ gμ_BΔB/ħ for a field step ΔB (Nakata et al. 2014).

The two-mode equations are integrated directly (ODE). The full lattice GP equation iψ̇ = Hψ + U|ψ|²ψ tests the
two-mode reduction.

**References:**
* Demokritov et al., Nature 443, 430 (2006); Pitaevskii and Stringari, *Bose–Einstein Condensation and
  Superfluidity* (OUP 2016); Hohenberg, Phys. Rev. 158, 383 (1967)
* Smerzi, Fantoni, Giovanazzi and Shenoy, PRL 79, 4950 (1997); Raghavan et al., PRA 59, 620 (1999);
  Milburn et al., PRA 55, 4318 (1997)
* Troncoso and Núñez, Ann. Phys. 346, 182 (2014); Nakata, van Hoogdalem, Simon and Loss, PRB 90, 144419 (2014)

## Run

```bash
qkt check tutorials/34_magnon_bec_josephson/input.toml       # film of 4 layers, gap 0.15
python tutorials/34_magnon_bec_josephson/check.py            # Python API only, ~20 s
```

## Input

Square-lattice ferromagnetic film: |J|S = 1 within a layer, |J_z|S = 0.5 between layers, K = 0.05 (hard axis, so the
magnons repel with U = 2K), B_z = 0.2 (gap 0.15). From Python:

```python
from qinetic.analysis import bec as B
gas = B.MagnonGas(model, N=200)                          # or perpendicular=B.ferromagnetic_stacking(0.5), Nz=80
gas.density(mu, T); gas.critical_density(T); gas.condensate(n, T)   # mu, n0, n_th, fraction
B.band_minimum(model)                                    # E_min, minima (g of them), mass tensors
wl = B.weak_link_chain(model, 10, 10, link=0.02)         # | weak link | ; offset_right = Delta B
tm, info = B.two_mode_from_lattice(wl["H"], wl["left"], U=B.hartree_U_from_anisotropy(0.05))
tm.evolve(NT, z0, phi0, t); tm.plasma_frequency(NT); B.TwoMode.lambda_c(z0, phi0)
B.lattice_gp(wl["H"], U, B.lattice_initial(info, NT, z0, phi0), t)
```

![Magnon density n(μ) of the 2D and stacked lattices against the closed forms; condensate fraction vs grid size (2D → 0, 3D → 1 − n_c/n); Josephson oscillations and self-trapping, lattice GP vs two-mode ODE; lattice current–phase relation vs sin Δφ](../../docs/images/tutorial_34_bec_josephson.png)

## Comparison (`check.py`, T = 0.5 |J|S)

| quantity | Qinetic | expected |
|---|---|---|
| E_min, mass | 0.15, 0.5 | B − K(2S − 1), 1/(2\|J\|S) |
| 2D n, δ/T = 0.02 (grid 200²) | 0.160544 | 0.160544 (exact lattice series) |
| 2D dn/d ln(1/δ), δ → 0 | 0.0397887 | mT/2π = 0.0397887 |
| 2D n_c(400) − n_c(200) | 0.05515 | (mT/π) ln 2 = 0.05516 |
| 2D condensate fraction, N = 100 → 800 | 0.268 → 0.009 | → 0 (no BEC) |
| 3D n_c/[ζ(3/2)m₃(T/2π)^{3/2}] − 1, T = 0.01 | 1.289·10⁻³ | 1.284·10⁻³ (first lattice correction) |
| 3D n_c, grids 40, 80 (Richardson) | 0.031848 | 0.031854 (lattice series) |
| 3D condensate fraction, n = 2n_c | 0.4996 | 1 − n_c/n = 0.5 |
| 3D T_c/T_c^par − 1, n = 0.002 | −7.29·10⁻³ | −7.14·10⁻³ |
| film subbands, L = 4 | 2·10⁻¹⁵ error | 2J_zS(1 − cos nπ/L) |
| K M/(link·\|J\|S), link 10⁻³ | 0.9943 | 1 + O(link) |
| lattice I(φ) − I_c sin φ | 10⁻¹⁶ | 0 |
| lattice I_c/2K√(N₁N₂), link 0.02 | 0.9985 | 1 |
| ω_p, Λ = 2: two-mode ODE, lattice GP | 0.0062010, 0.0061979 | 2K√(1 + Λ) = 0.0062011 |
| Λ_c, z₀ = 0.6, φ₀ = 0, π (ODE) | 10, 1.11111 | 10, 10/9 |
| min z at 0.8 Λ_c, 1.25 Λ_c (z₀ = 0.9; lattice) | −0.899, 0.446 | oscillation, self-trapped |
| ac ω_J, ΔB = 0.02 (lattice) | 0.0202846 | √(Δμ² + 4K²) = 0.0202883; ΔB = 0.02 |

**Try next:** two minima at ±k_min, as in YIG (add an antiferromagnetic exchange two cells apart along x in a strong
field; `band_minimum` finds g = 2); an attractive interaction (K_a < 0, easy axis); a longer weak link.
