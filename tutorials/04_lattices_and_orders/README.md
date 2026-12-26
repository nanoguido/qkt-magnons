# 04 · Lattices and magnetic orders

**Goal:** write a crystal structure (preset or explicit) and a magnetic order (collinear or not), and check them with
`qkt check` and `qkt symmetry`.

**Physics.** The kagome ferromagnet has three magnon bands. With nearest-neighbour DMI and a second-neighbour
exchange J_NN = J_N/2 they carry Chern numbers (1, −2, 1). Bands of opposite Chern number dominate κ_xy at different
temperatures, so κ_xy changes sign as T grows.

**Publication:** A. Mook, J. Henk and I. Mertig, PRB **89**, 134409 (2014), Fig. 11: J_N = 4 meV, J_NN = 2 meV,
D = 1 meV, s = 1.

## Run

```bash
qkt check tutorials/04_lattices_and_orders/input.toml
qkt symmetry tutorials/04_lattices_and_orders/input.toml -o results/tutorial_04
qkt bands tutorials/04_lattices_and_orders/input.toml -o results/tutorial_04
qkt run tutorials/04_lattices_and_orders/input.toml -o results/tutorial_04      # about 2 s
python tutorials/04_lattices_and_orders/check.py
```

## What to look at

* `qkt check` lists the sites, the order and the neighbour **shells**: `shell = 1, 2` in `[[interaction]]` refer
  to this list (here |d| = 1 and √3).
* `qkt symmetry` prints the magnetic point group (24 operations, primed ones combine with time reversal) and the
  allowed tensors: one Hall component, x;y = −y;x, and no second-order response (the lattice has inversion).
* Units: `[units] energy_meV = 1` allows `J = "-4 meV"` and `"40 K"`. `bulk.json` stores k_B T in meV; κ_xy per
  cell in code units becomes W/K after division by the cell area, 2√3, and multiplication by k_B·meV/ħ.
* The small field `Bz = 0.05 meV` gaps the Goldstone mode at Γ (the paper has none); `check.py` uses the same field.
* The paper's printed equations and its figures differ by an overall sign (benchmark README, item 1). `check.py`
  compares κ_xy with Eq. (12) as printed, and only sign-independent statements with the figures.

### The same lattice, written explicitly

The preset `type = "kagome"` is equivalent to (`qkt run` gives identical numbers):

```toml
[lattice]
a1 = [2.0, 0.0]
a2 = [1.0, 1.7320508075688772]
sites = [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8660254037844386]]
names = ["A", "B", "C"]
spins = [1, 1, 1]
```

Other presets: `square`, `square_neel` (two-site cell for a Néel order), `triangular`, `honeycomb`, `lieb`; `a` sets
the nearest-neighbour distance. An explicit cell is needed for anything else (tutorial 03 writes the honeycomb this
way).

### Orders

* Collinear: `spins = [1, -1, ...]`, one ±1 per site (tutorials 01 to 03).
* Non-collinear: `directions = [[x, y, z], ...]` or `angles = [[theta, phi], ...]` in degrees, one per site. Add
  `relax = true` to start from a guess and let `qkt` find the nearest classical minimum. Example, the kagome
  antiferromagnet with jarosite DMI (`examples/kagome_afm_jarosite.toml`):

  ```toml
  [lattice]
  type = "kagome"
  angles = [[90, 0], [90, 120], [90, 240]]   # coplanar 120-degree guess
  relax = true
  ```

  `qkt check` reports the relaxed umbrella, θ = 88.403°: the canting 1.597° is the value of
  tan 2η = 2D_p/(√3J + D) (Elhajal, Canals and Lacroix, PRB 66, 014422 (2002)).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Mook et al. (2014) |
|---|---|---|
| Chern numbers | (1, −2, 1) | (1, −2, 1) |
| κ_xy(T), 40–300 K | Eq. (12) to 1e-10 | Eq. (12) |
| sign change of κ_xy | 108.5 K | 113 K (text); 108.6 K from Eq. (12) |

The 4 % difference in T_s is discussed in `benchmarks/mook2014_kagome_fm/README.md` (item 3); the tolerance is 5 %.

## Try next

* `J = "-0.4 meV"` for J_NN: phase (1, 0, −1), no sign change of κ_xy (Fig. 7).
* Remove `[field]`: compare the gap printed by `qkt check`.
* Run `qkt check` and `qkt symmetry` on `examples/kagome_afm_jarosite.toml`: a non-collinear order with a thermal
  Hall effect.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_04_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_04_bulk_heat.png)
<!-- /figures -->
