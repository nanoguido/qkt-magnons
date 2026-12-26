# 06 · Multilayers, sliding and strain

**Goal:** build a bilayer from a monolayer with `[layers]`, then lower its symmetry by sliding one layer or by
straining the lattice, and follow the allowed responses with `qkt symmetry`.

**Physics.** Two honeycomb ferromagnets with DMI, stacked AB and coupled by one vertical bond per cell, have four
magnon bands with Chern numbers (0, −2, 0, 2) and a thermal Hall effect. The AB bilayer keeps inversion, so
there is no second-order response. Sliding or strain removes C3; a layer potential or an electric field would
remove inversion.

**Publication:** D. Ghader, New J. Phys. **23**, 053022 (2021): the "D model", J = 1, D = 0.1 J, J⊥ = 0.3 J,
easy axis 𝒜 = 0.25 J, S = 1, U = 0; Hamiltonian of Supplementary Note 1, κ_xy from Eq. (6).

## Run

```bash
qkt check tutorials/06_multilayers_and_strain/input.toml
qkt symmetry tutorials/06_multilayers_and_strain/input.toml -o results/tutorial_06
qkt bands tutorials/06_multilayers_and_strain/input.toml -o results/tutorial_06
qkt run tutorials/06_multilayers_and_strain/input.toml -o results/tutorial_06      # about 15 s
python tutorials/06_multilayers_and_strain/check.py
```

## What to look at

* `[layers]`: `number`, `stacking = "AB"` and the order of each layer, `spins = [[1, 1], [1, 1]]`. Intralayer
  `[[interaction]]` tables act in every layer; an interlayer one has `layers = [0, 1]` and couples every pair within
  `cutoff` (3D distance, with `interlayer_distance = 1`).
* The cutoff. Here 1.05 keeps exactly the vertical B1–A2 bond of the paper (the next pair is at 1.155). For
  couplings that depend on distance, add `decay_length`, J(d) = J e^{−(d−d0)/decay_length}, and take a cutoff
  where the coupling is negligible (≥ 4.5 in `examples/afm_bilayer_sliding.toml`): otherwise pairs enter abruptly
  at the cutoff when the layers slide.
* `qkt check` lists the shells of the stacked cell by in-plane distance, mixing the two layers; `shell = 1, 2` in
  intralayer tables still means the monolayer shells.
* `qkt symmetry`: 12 operations including C3z and P. Linear: one Hall component; second order: none.

### Sliding

```toml
[layers]
sliding = [0.0, 0.3]      # extra in-plane shift of the top layer
```

`qkt symmetry` on this file: the group drops to {E, P, C2x′, Mx′}. C3 is gone, so κ_xx ≠ κ_yy and κ_xy ≠ −κ_yx
are allowed; P survives, so the second order still vanishes. In `examples/afm_bilayer_sliding.toml` (Néel layers with
antiparallel Néel vectors, zero net moment) the Hall coefficient at T = 1 is −0.032 per cell for AB stacking,
vanishes at sliding (0, 1) (AA) and is +0.032 at (0, 2) (BA): the sign follows the stacking.

### Strain

```toml
[strain]
uniaxial = 0.01           # 1 % stretch
angle = 90                # along y
poisson = 0.16            # transverse contraction

[[interaction]]
type = "heisenberg"
J = 1.0
shell = 1
strain_exponent = 3.0     # J(d) = J (d0/d)^3: every bond follows its new length
```

This deforms the lattice itself (bonds are selected on the undeformed one). On the Néel honeycomb monolayer
(`examples/afm_honeycomb_strain.toml`) `qkt symmetry` goes from 24 to 8 operations: κ_xx ≠ κ_yy, and the
second-order heat response goes from one independent component (the trefoil, x;yy = −x;xx = y;xy) to three. For a
bond-dependent exchange on an undeformed lattice, use `direction` instead (tutorial 05).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Ghader (2021) |
|---|---|---|
| bands on the path | Supplementary Note 1 to 1e-14 | Supplementary Note 1 |
| Chern numbers [C4, C3, C2, C1] | [0, −2, 0, 2] | [0, −2, 0, 2] |
| κ_xy per area at T = 0.5, 1, 2 | −0.034123, −0.22522, −0.43475 | Eq. (6): the same to 1e-10 |
| second-order heat current | 3e-17 (zero) | zero (inversion, U = 0) |

Eq. (6) is evaluated with the Berry curvature of the paper's 8 × 8 matrix. The magnitudes printed in the paper's
figures are not compared: their normalization is not stated (benchmark README, item 4).

## Try next

* Antiparallel layers: `spins = [[1, 1], [-1, -1]]`, `D = 0.0`, interlayer `J = 0.1` and `[field] Bz = 0.35`. This
  is the LAFM U model of Fig. 3(a) (the bands equal Supplementary Note 2 to 1e-14); two of its bands cross along a
  closed line around K (benchmark README, item 1).
* `stacking = "AA"`: `qkt symmetry` gives 24 operations, and `qkt check` the Chern numbers (−1, −1, 1, 1).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_06_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_06_bulk_heat.png)
<!-- /figures -->
