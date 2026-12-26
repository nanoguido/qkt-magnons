# 10 · Finite geometries: ribbon, torus, flake

**Goal:** solve the same magnet as a ribbon, a torus and a flake with the temperature set on every site, and see
how each connects to the bulk coefficients.

**Physics.** In a finite sample the kinetic equation is solved in real space with the real temperature profile:
no gradient expansion. Far from the edges the result must be the bulk one. The second-order transverse current is
a total derivative, j = d/dy[μ(T) T′]: it averages to zero around a torus (no edges), so the net current through
a strip is set by the edges. Spin and energy are conserved on every site.

**Publication:** G. Sáez, A. Qaiumzadeh and R. E. Troncoso (2026), the PT-symmetric Néel antiferromagnet of
`examples/afm_honeycomb.toml`: J₁ = 1, D₂ = 0.3, K = −0.1, S = 1; Table IV at k_BT = J₁.

## Run

```bash
qkt run tutorials/10_finite_geometries/input.toml -o results/tutorial_10      # about 10 s (the torus: 8 s)
python tutorials/10_finite_geometries/check.py
```

Output: `bulk.json`, `ribbon.json` (profiles across the ribbon), `torus.json`, `flake.json` (site maps, currents
through the central cut, continuity errors) and their figures.

## What to look at

* `[ribbon]`: `Ny` cells across, `Nkx` k points along. `profile = "plateau"`: a uniform gradient in the centre
  that fades at the edges. `centre` is the local coefficient κ_{x;yy}(τ) in the middle (`ribbon_profiles.png`).
* `[torus]`: T = T₀ + (g/q) sin(qy) on a ribbon closed along y. `mean` is the net current, `local` the coefficient
  from the cos 2qy harmonic. It approaches the bulk as (q l)² (l: mean free path): compare `Ny` and `2 Ny`.
* `[flake]`: open on all sides (`flake_maps.png`). Its net current through the central cut depends on the edges;
  the continuity equations hold on every site.
* The bulk series κ²τ² + κ¹τ + κ⁰ is compared at the τ of the finite geometries (τ = 1).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Sáez *et al.* |
|---|---|---|
| bulk κ⁽²⁾_{x;yy}, κ⁽⁰⁾_{x;yy}, κ⁽¹⁾ | 0.20262, −0.040346, 0 | 0.203, −0.0403, 0 (Table IV) |
| ribbon centre, τ = 1 (Ny = 30) | 0.16194 | κ⁽²⁾ + κ⁽⁰⁾ = 0.1627 |
| torus local coefficient, τ = 1 (Ny = 192) | 0.16208 | 0.1627 |
| torus net current / peak current | 6e-12 | 0 (total derivative) |
| flake continuity error (spin, energy) | 2e-15, 1e-14 | 0 |
| ribbon magnetization at the centre | 1e-10 | 0 (PT) |

The ribbon and torus agree with the bulk to 0.5 %; the rest is the finite width (torus: 0.1015, 0.1426, 0.1578,
0.1621 for Ny = 24, 48, 96, 192).

## Try next

* `tau = [5.0]`: the mean free path grows and wider ribbons and tori are needed to reach the bulk.
* `[field] Bz = 0.2` breaks PT: a magnetization appears and with it the linear thermal Hall current (`first_order`
  in `ribbon.json`; Table IV: κ_xy = 0.0042).
* `examples/afm_armchair_ribbon.toml`: armchair edges and `direction = "across"`, the geometry of Fig. 3 of the paper.
* `[flake] relax_order = true` (tutorial 09): the order relaxed spin by spin with free edges.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_10_bands.png)

**`flake_maps.png`**: flake: accumulation maps ([flake])

![flake: accumulation maps ([flake])](../../docs/images/tutorial_10_flake_maps.png)

**`ribbon_profiles.png`**: ribbon: current profiles ([ribbon])

![ribbon: current profiles ([ribbon])](../../docs/images/tutorial_10_ribbon_profiles.png)
<!-- /figures -->
