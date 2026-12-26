# 09 · Field sweep and spin flop

**Goal:** let `qkt` find the magnetic order in a field (Néel, spin flop, polarized) and compare the critical fields
with the paper's formulas.

**Physics.** A field along the easy axis of an antiferromagnet first keeps the Néel order, then flips the moments
into the plane (spin flop, B₁) and cants them towards the field until they saturate (B₂). With `relax = "global"`
the order in `[lattice]` is only a starting point: `qkt` takes the lowest classical state, builds local frames
for every spin and expands about it (a bosonic BdG model).

**Publication:** R. R. Neumann, A. Mook, J. Henk and I. Mertig, arXiv:2109.00278 (2021), Eqs. (1)-(6) and Table I:
MnPS3, J = 1.54, J_z = 1.541, J_a = 0.02 meV, S = 5/2, sublattice anisotropy A = 0.1 meV.

## Run

```bash
qkt check tutorials/09_field_sweep_spin_flop/input.toml      # prints the relaxed order
qkt bands tutorials/09_field_sweep_spin_flop/input.toml -o results/tutorial_09
python tutorials/09_field_sweep_spin_flop/check.py           # about 10 s: it sweeps the field
```

## What to look at

* `[lattice] relax = "global"`, a general `exchange` tensor per bond, and `[anisotropy] K = [-0.1, 0.0]`: one
  value per site (A on sublattice A only).
* `qkt check` lists the direction of every spin at the field of the input (10 meV: spin flop, canted).
* The order is not written to a file; `check.py` reads it in Python, `C.model_from_config(cfg)["directions"]`,
  and changes `Bz` to sweep the field. Along the sweep (S^z/S of the two sublattices):

| g μ_B B (meV) | 1 | 3 | 5 | 10 | 15 | 20 | 23.5 |
|---|---|---|---|---|---|---|---|
| S^z_A/S, S^z_B/S | +1, −1 | −0.33, +0.07 | −0.28, −0.16 | −0.46, −0.42 | −0.67, −0.65 | −0.88, −0.87 | −1, −1 |

  The anisotropy on A alone makes the two sublattices cant differently.
* In the spin-flop phase the energy does not fix the in-plane angle of the moments; the relaxation picks one, and
  the bands (and Chern numbers) depend on it (see `benchmarks/neumann2022_honeycomb_afm_field/README.md`).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Neumann *et al.* |
|---|---|---|
| order at 0.99 B₁ / 1.01 B₁ | Néel / spin flop | B₁ = 2.2025 meV (Eq. 5), 2.202 (Table I) |
| order at 0.998 B₂ / 1.002 B₂ | spin flop / polarized | B₂ = 22.860 meV (Eq. 6), 22.860 (Table I) |
| S^z_A/S, S^z_B/S at 10 meV | −0.458392, −0.416458 | −0.458392, −0.416458 (minimum of the classical energy, Eqs. 1-4) |

## Try next

* `K = [0.0, 0.0]` (bulk MnPS3, B₁ = 0.416 meV): in the spin-flop phase both sublattices cant alike,
  S^z/S = −B/B₂, linear up to saturation (the energy behind Eq. 6). Near B₁ the relaxation is slow (the spin flop
  is almost degenerate with the Néel state: J_z − J = 0.001 meV).
* Add `[calculation]` and `[bulk]` with `observables = ["heat"]`: the thermal Hall effect of the canted phase,
  which the paper follows across B₁, B₂ and the topological transitions.
* `examples/afm_honeycomb_field.toml`: the antiferromagnet of the method paper in a field, also relaxed site by site
  in a flake (`[flake] relax_order = true`; the edges flop first).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_09_bands.png)
<!-- /figures -->
