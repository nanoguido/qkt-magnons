# 07 · Light: a dc spin current from magnons

**Goal:** compute the dc spin current that linearly polarized light drives through an antiferromagnet, and
compare it with the paper's formulas.

**Physics.** Light of frequency ω creates pairs of magnons out of the ground state. When the crystal breaks
inversion, the pairs carry a net spin current at second order in the field, J = σ(ω)|E|², with no injection part
for linear light (a *shift* current). Here the electric field couples through the exchange-striction polarization
of each bond, H′ = Σ E_x Π_i S_i·S_{i+1}: a second "exchange" with Π in place of J.

**Publication:** K. Fujiwara, S. Kitamura and T. Morimoto, PRB **107**, 064403 (2023), Sec. III.2.1, Fig. 3
(2SJ = 1, 2SδJ = 0.2, 2SΠ = 1, 2SδΠ = 0.1), Eqs. (19) and (33).

## Run

```bash
qkt run tutorials/07_light/input.toml -o results/tutorial_07      # about 2 s
python tutorials/07_light/check.py
```

Output: `light.json` (per polarization: `current`, `shift`, `injection` (J_x, J_y) and `absorption` for each ω) and
`light_spectra.png`.

## What to look at

* `[light]`: `coupling = "striction"` and the `striction` list, written like `[[interaction]]` tables with Π in
  place of J. `N = [400, 1]` puts k points only along the chain.
* The current is a density per unit area (∫d²k/(2π)²); with `a2 = (0, 1)` and no bond along y this is the
  per-chain current of the paper.
* `injection` vanishes for linear light, and `polarization = "y"` (E ⊥ chain) gives exactly zero.
* The isotropic chain is gapless (Goldstone mode at k = 0); `qkt` notes it and shifts the k grid by half a step.

## Comparison with the publication (`check.py`)

| ω (units of 2SJ) | 0.4 | 1.0 | 1.6 | 1.9 |
|---|---|---|---|---|
| σ, Qinetic (γ = 0.02) | −0.0020176 | −0.0023019 | −0.0037883 | −0.0082314 |
| σ, Eq. (19) (δ = γ) | −0.0020180 | −0.0023020 | −0.0037883 | −0.0082315 |
| σ, Eq. (33) (δ → 0) | −0.00045 | −0.00129 | −0.00307 | −0.00860 |

The package and Eq. (19) agree to 10⁻⁴ (relative; the rest is the k grid). Eq. (33) is the clean limit: near the
two-magnon edge (1.96) the resonant part dominates and the damped value is within 5 % of it; at low ω the term
∝ γ that Eq. (19) keeps dominates (see `benchmarks/fujiwara2023_magnon_spin_shift_current/README.md`).

## Try next

* `striction` with Π_e/Π_o = J_e/J_o (e.g. 0.8 and 1.2): the vertex commutes with H and σ vanishes at
  every ω.
* `gamma = 0.005` and `N = [3000, 1]`: the off-resonant term, ∝ γ, shrinks and σ moves towards Eq. (33).
* The default coupling, `coupling = "ac"`: the field enters through the Aharonov-Casher phase of the moving
  magnetic moments, K(k) → K(k + A) with A = λE × ẑ (benchmark `wang2024_ac_spin_photogalvanic`;
  `examples/afm_ribbon_light.toml`). `coupling = "zeeman_z"` with `g = [...]`: an ac magnetic field along the order
  (`examples/afm_chain_zeeman_light.toml`).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_07_bands.png)

**`light_spectra.png`**: absorption spectra ([light])

![absorption spectra ([light])](../../docs/images/tutorial_07_light_spectra.png)
<!-- /figures -->
