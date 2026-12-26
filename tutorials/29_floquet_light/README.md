# 29 · Floquet engineering with light

**Goal:** drive a model with circularly polarized light and compute its photo-induced topology and Hall response.

**Physics.** Light enters every bond as a time-dependent Peierls phase. For magnons this is the Aharonov–Casher phase
of the electric field. When the photon energy is above the bandwidth, the system follows an effective Hamiltonian:

H_eff = H₀ + Σ_m [H_m, H₋ₘ] / (m ω)

* H₀ renormalizes every bond by J₀(A₀|d|) (dynamical localization).
* The commutator, nonzero only for circular light, acts like a Haldane next-nearest-neighbour term: it opens a gap
  2(vA₀)²/ω at K and K′ and gives Chern bands.
* The sign follows the helicity. Linear light only moves the Dirac point.

The run drives a honeycomb ferromagnet without DMI, which has no thermal Hall effect of its own. Light gives it
magnon Chern bands and κ_xy ≠ 0. `check.py` also does graphene, where light gives a quantized photo-induced Hall
effect.

**References:**
* Oka and Aoki, PRB 79, 081406 (2009)
* Kitagawa, Oka, Brataas, Fu and Demler, PRB 84, 235108 (2011)
* Owerre, J. Phys. Commun. 1, 021002 (2017)
* Meier and Loss, PRL 90, 167204 (2003)

## Run

```bash
qkt check tutorials/29_floquet_light/input.toml     # Chern numbers of the driven bands
qkt run   tutorials/29_floquet_light/input.toml     # -> results/tutorial_29
python tutorials/29_floquet_light/check.py results/tutorial_29
```

## Input

```toml
[floquet]
omega = 5.0              # photon energy (energy units of the input)
A0 = 0.6                 # Peierls phase per unit length: e A0 / hbar (electrons),
                         # g mu_B E0 / (hbar c^2) (magnons, Aharonov-Casher)
polarization = "left"    # "right", or "linear" with angle = ...
```

Every other table (`[bulk]`, `[ribbon]`, `[finite]`, `[transport]`, ...) then runs on the driven model. From
Python: `models.floquet.effective_model(model, omega, A0, "left")`, and `quasienergies(model, k, omega, A0)` for the
exact Floquet spectrum.

**Assumptions.**
* The Floquet bands are filled as in equilibrium, which presumes a weak coupling to a bath.
* The model needs no pairing: fermions, or collinear ferromagnets.
* For magnons, a realistic Aharonov–Casher phase is small: the effect goes as A₀⁴.

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| magnons, A₀ = 0.1: gap at K | 2.244 × 10⁻³ | 2(vA₀)²/ω = 2.250 × 10⁻³ |
| magnons: E(Γ) | 0.30769 | B + 3J₁S(1−J₀(A₀)) + 6J₂S(1−J₀(√3A₀)) |
| magnons: Chern, left / right | (+1, −1) / (−1, +1) | helicity |
| magnons: κ_xy, right / left / linear | −1 / 1 / 0 (ratio) | |
| graphene: gap at K, K′ | 4.487 × 10⁻³ | 9t²A₀²/2ω = 4.5 × 10⁻³ |
| graphene: \|σ_xy\| | 0.9985 e²/h | 1 |
| graphene, linear light | gapless | |
| H_eff vs exact quasienergies | error ∝ 1/ω² (ratio 4.11 for ω → 2ω) | 4 |

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_29_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_29_bulk_heat.png)
<!-- /figures -->
