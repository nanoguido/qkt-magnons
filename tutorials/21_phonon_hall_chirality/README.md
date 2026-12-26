# 21 · Phonon Hall effect and phonon angular momentum

**Goal:** give phonons Chern bands and a thermal Hall effect, and compute the angular momentum they carry.

**Physics.** Phonons are time-reversal symmetric, so their Berry curvature cancels between k and −k. The Raman
spin-phonon interaction h·L^z (L^z = q_x p_y − q_y p_x, a magnetic ion's spin coupled to its own rotation) breaks
time reversal. The bands then acquire Chern numbers and heat flows sideways: the phonon Hall effect, observed in
Tb₃Ga₅O₁₂. Each phonon also carries an angular momentum l_n(k). Without the Raman term it is odd in k; with it, the
crystal holds a net phonon angular momentum J in equilibrium.

**Publications:** Strohm, Rikken and Wyder, PRL **95**, 155901 (2005) (experiment); Zhang, Ren, Wang and Li, PRL
**105**, 225901 (2010) (Chern numbers); Zhang and Niu, PRL **112**, 085503 (2014) (angular momentum).

## Run

```bash
qkt bands tutorials/21_phonon_hall_chirality/input.toml -o results/tutorial_21
qkt run   tutorials/21_phonon_hall_chirality/input.toml
python tutorials/21_phonon_hall_chirality/check.py results/tutorial_21
```

## Input

```toml
[phonons]
masses = [1.0, 1.3]
directions = "xy"
raman = 0.1          # h; one value or one per site
```

The term is written in the gauge form ½(p − A q)² with A = h J per site. It shifts a circularly polarized mode of
frequency ω to √(ω² + h²) ± h (tests), and the Hamiltonian stays positive for any h.

## What to look at

* `topology.json`: Chern numbers (bosons: decreasing frequency) [−1, 0, 0, 1], all zero at h = 0.
* `bulk.json`: κ_xy ≠ 0, odd in h.
* From Python:

```python
from qinetic import QKTGrid, analysis as AN
g = QKTGrid(model, N=48, shift=0.37)
r = AN.phonon_angular_momentum(g, T=0.5)
r["l"]        # angular momentum of every band at every k (units of hbar)
r["J"]        # equilibrium angular momentum per cell: thermal + zero-point
```

## Comparison (`check.py`)

| quantity | check |
|---|---|
| Chern numbers | an independent calculation in check.py from the classical equations of motion q̈ + 2A q̇ + D q = 0 |
| κ_xy | full kinetic response = Matsumoto–Murakami band formula |
| J | zero at h = 0, odd in h |

## Try next

* `raman = 0` and `directions = "xyz"`: the chiral phonons of hBN. l_n(k) is opposite at the K and K′ valleys
  (Zhang and Niu 2015).
* Raman on one sublattice only: `raman = [0.1, 0.0]`.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_21_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_21_bulk_heat.png)
<!-- /figures -->
