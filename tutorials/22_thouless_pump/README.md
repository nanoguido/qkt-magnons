# 22 · Thouless pump

**Goal:** move charge with no bias, only by slowly cycling the Hamiltonian, and see that the amount is quantized.

**Physics.** In the Rice–Mele chain, the hoppings v, w and the staggered potential Δ are varied around a loop that
encircles the gapless point (v = w, Δ = 0). The Wannier centre of the filled band then slides by exactly one
lattice constant per cycle: one electron crosses every cell. The pumped charge is the Chern number of the band on
the (k, φ) torus, the same invariant as the quantum Hall effect, with time playing the role of k_y.

**Publications:** D. J. Thouless, PRB **27**, 6083 (1983); Rice and Mele, PRL **49**, 1455 (1982); experiments:
Lohse *et al.*, Nat. Phys. **12**, 350 (2016); Nakajima *et al.*, Nat. Phys. **12**, 296 (2016).

## Run

```bash
qkt run tutorials/22_thouless_pump/input.toml          # -> results/tutorial_22/pump.csv, pump.json
python tutorials/22_thouless_pump/check.py results/tutorial_22
```

## Input

```toml
[pump]
steps = 48
N = [60, 1]                                       # a chain: k grid N x 1
vary = [{ path = "hopping.0.bonds.0.4", offset = -1.0, cos = -0.5 },   # v = 1 + 0.5 cos phi
        { path = "hopping.0.bonds.1.4", offset = -1.0, cos = 0.5 },    # w = 1 - 0.5 cos phi
        { path = "onsite.0.eps", sin = 0.5 },                          # +Delta on A
        { path = "onsite.1.eps", sin = -0.5 }]                         # -Delta on B
```

Every entry of `vary` sets one number of the input, located by its `path` (table, list index, key, ...), to
x(φ) = offset + cos·cos φ + sin·sin φ. The rest of the file stays fixed and sets the φ = 0 point used by
`qkt check`.

## What to look at

* `pump.csv`: P(φ), followed continuously. It grows by exactly 1 per cycle, starting at 0.25, the middle of the
  A–B bond.
* `pump.json`: Q = +1. With `sin` → −`sin` the loop runs the other way and Q = −1. A loop that does not
  encircle (v = w, Δ = 0), e.g. `cos = ±0.2` with offset −1.5 and −0.5, gives Q = 0.
* Bosons (magnons, phonons): give `bands = [...]`. The same Wilson-loop machinery follows a bosonic band group.

## Reference figure

`check.py` writes this figure (also into your results folder), so you can compare it with your own run.

![Polarization over one pump cycle (`pump.csv`): it advances by exactly one cell, Q = 1.](../../docs/images/tutorial_22_pumped_polarization.png)

Polarization over one pump cycle (`pump.csv`): it advances by exactly one cell, Q = 1.

## Comparison (`check.py`)

| quantity | Qinetic | independent |
|---|---|---|
| pumped charge per cycle | +1 | Chern number of the (k, φ) torus, FHS on a 2×2 H(k, φ) written in check.py |
| P(φ = 0) | 0.25 | middle of the strong bond |
