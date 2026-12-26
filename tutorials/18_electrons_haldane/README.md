# 18 · Electrons: the quantum Hall effect without a field

**Goal:** compute the Hall conductivity of electrons and their thermal Hall conductivity, with the same input
format and engine as for magnons.

**Physics.** In the Haldane model, a complex second-neighbour hopping breaks time reversal. The filled band then has
Chern number ±1, and σ_xy is quantized (TKNN). In an insulator, the heat carried by the same electrons obeys the
Wiedemann–Franz law, κ_xy = (π²/3)(k_B/e)² T σ_xy.

**Publications:** F. D. M. Haldane, PRL **61**, 2015 (1988); D. J. Thouless *et al.*, PRL **49**, 405 (1982).

## Run

```bash
qkt check tutorials/18_electrons_haldane/input.toml        # bands, mu in the gap, Chern numbers
qkt run   tutorials/18_electrons_haldane/input.toml -o results/tutorial_18
python tutorials/18_electrons_haldane/check.py results/tutorial_18
```

## What to look at

* `[model] statistics = "fermi"` and `mu`: the energies are measured from the chemical potential.
* `[charges] charge = [1, 1]`: the electric charge per site. With it, `"charge"` is an observable and the drive
  `"electric"` is a uniform field, j = σE.
* `linear_charge_electric.hall` is σ_xy per cell (e = ħ = 1). Divide by the cell area, 3√3/2, and multiply by 2π:
  the result is σ_xy in units of e²/h.
* **Sign.** With ṙ = v − k̇ × Ω, k̇ = qE and Ω = ∇×A (A = i⟨u|∇u⟩):
  σ_xy = −q² ∫ f Ω d²k/(2π)², i.e. σ_xy = −(e²/h) C_filled. `check.py` computes C_filled from its own 2×2
  Hamiltonian.
* The thermal Hall conductivity comes entirely from the magnetization correction: the local current vanishes in an
  insulator (`hall_local` ≈ 0).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| C of the filled band | −1 | −1 (Kubo formula, computed in `check.py`) |
| σ_xy / (e²/h) | 0.99998 | 1 |
| κ_xy / (T σ_xy) | 3.28992 | π²/3 = 3.28987 |

## Try next

* `mu = -1.5`: a metal. σ_xy is no longer quantized, and the Lorenz ratio of κ_xx/σ_xx approaches π²/3 as T → 0.
* Set the staggered potential above 3√3 t₂ ≈ 0.52 (`eps = ±0.6`): a trivial insulator, σ_xy = 0.
* Tutorial 19: the nonlinear Hall effect of a time-reversal symmetric metal.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_18_bands.png)

**`bulk_charge.png`**: bulk charge

![bulk charge](../../docs/images/tutorial_18_bulk_charge.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_18_bulk_heat.png)
<!-- /figures -->
