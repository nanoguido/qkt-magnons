# 05 · Second-order responses

**Goal:** compute responses quadratic in the temperature gradient, read their tensor components, and predict which
ones survive with `qkt symmetry`.

**Physics.** Without DMI the honeycomb antiferromagnet has no spin Nernst effect. Make one bond direction stronger
than the other two and C3 is gone: a temperature gradient then drives a spin current **quadratic** in ∇T and linear
in the relaxation time τ, set by an "extended Berry-curvature dipole". It flows perpendicular to the gradient.

**Publication:** H. Kondo and Y. Akagi, Phys. Rev. Research **4**, 013186 (2022), Eq. (10) and Fig. 3: J2 S = 1
(vertical bonds), J1 S = 0.1 (oblique bonds), κS = 0.01, T0 = 0.1.

## Run

```bash
qkt symmetry tutorials/05_second_order/input.toml -o results/tutorial_05
qkt run tutorials/05_second_order/input.toml -o results/tutorial_05      # about 5 s
python tutorials/05_second_order/check.py
```

## What to look at

* `orders = [1, 2]` computes the linear and the second-order coefficients. Here the bond-dependent exchange uses
  `direction = [...]` in `[[interaction]]`, as the paper does (the lattice itself is not deformed; for a real strain,
  with deformed bonds, see tutorial 06).
* The second-order current is j_c = −Σ_n τⁿ Σ_ab α⁽ⁿ⁾_{c;ab} ∂_aT ∂_bT (ab symmetric). `bulk.json` stores, per
  temperature, `second_spin_gradient` → `"n=2"`, `"n=1"`, `"n=0"` (the power of τ) → `"c;ab"`, e.g. `"y;xx"`: the
  current along y for a gradient along x. The CSV has the same numbers in columns `second_n=1_y;xx`, etc.
* `qkt symmetry`, spin current, second order: only τ¹ survives, with x;xy, y;xx and y;yy allowed. The run gives
  y;xx ≠ 0, x;xy = −y;xx/2 and **y;yy = 0**: symmetry allows it, but the dipole is a vector along x, so the current
  is j = τ(Λ·∇T)(ẑ×∇T). Symmetry gives the components that may appear, the theory can add zeros of its own.
* τ¹ coefficients are transport coefficients by default: the curl of the magnetization carried by the τ-linear
  distribution is removed (`tau1_magnetization = true`, following `transport`). This is what Eq. (10) computes.

## Comparison with the publication (`check.py`)

| T0 (units of J2 S) | 0.1 | 0.2 | 0.3 |
|---|---|---|---|
| C of Fig. 3, Qinetic | −0.18028 | −0.47309 | −0.60792 |
| Eq. (10) | −0.18028 | −0.47309 | −0.60792 |

Agreement to 1e-12 (the bands are gapped, the grid N = 150 is converged); Fig. 3 shows about −0.18 at J1 S = 0.1.
C is α⁽¹⁾_{y;xx} per unit area, in the paper's length unit (√3 nearest-neighbour distances), times (2π)² T0.
`check.py` also verifies the zeros: the other τ¹ components, the τ² and τ⁰ terms (the two magnon species are
degenerate, Eq. 12) and the linear spin Nernst effect (no DMI).

## Try next

* `J = 1.0` on all three bonds: C3 is back and y;xx vanishes. `qkt symmetry` still allows one τ¹ component (a
  three-fold pattern, y;xx = x;xy = −y;yy), but a dipole is a vector, and C3 leaves no vector.
* `spins = [1, -1]`: the current reverses (odd in the Néel vector).
* `tau1_magnetization = false` in `[bulk]`: the local current, +0.424 per cell at T0 = 0.1 instead of −0.205, a
  different quantity from Eq. (10) (see `benchmarks/kondo2022_nonlinear_spin_nernst/README.md`).
* `examples/afm_honeycomb.toml`: the DMI honeycomb antiferromagnet without strain, where C3 still allows a
  second-order **heat** current with a three-fold (trefoil) angular pattern, x;yy = −x;xx.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_05_bands.png)

**`bulk_spin.png`**: spin-current coefficients vs temperature (qkt run, [bulk])

![spin-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_05_bulk_spin.png)
<!-- /figures -->
