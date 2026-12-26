# 20 · Polarization and Wilson loops

**Goal:** find a topological phase that the Chern number does not see, from the Berry phases of the filled bands.

**Physics.** The Zak phase is the Berry phase of a band along a closed path across the zone. Divided by 2π, it is the
position of the band's Wannier centre in the cell, i.e. its polarization. In the 2D SSH model the lowest band has
C = 0 for every v, w. Its Wannier centre, however, jumps from the cell centre (v > w) to the corner (v < w): the
polarization goes from (0, 0) to (½, ½).

**Publication:** F. Liu and K. Wakabayashi, PRL **118**, 076803 (2017); J. Zak, PRL **62**, 2747 (1989).

## Run

```bash
qkt check tutorials/20_polarization_wilson_loops/input.toml       # prints Chern numbers and the polarization
qkt bands tutorials/20_polarization_wilson_loops/input.toml -o results/tutorial_20
python tutorials/20_polarization_wilson_loops/check.py results/tutorial_20
```

`topology.json` holds the Chern number of every isolated band (`null` where bands touch), the filled bands, their
polarization and the winding of the Zak phase across the zone (nonzero: a Chern group, and then P is undefined).

## What to look at

* The sites are written relative to the cell centre, so P = 0 means "charge at the centre". The polarization is
  defined mod 1 and depends on the choice of origin; differences between phases do not.
* The two middle bands touch: their Chern numbers are `n/a`. The filled band is isolated, so its Wilson loop is
  well defined.
* From Python:

```python
from qinetic import QKTGrid, analysis as AN
g = QKTGrid(model, N=40, shift=0.37)
AN.wilson_loop(g, [0], direction=0)["centres"]    # hybrid Wannier centres versus k_y
AN.zak_phase(g, [0], direction=0)                  # Berry phase versus k_y
AN.polarization(g, [0], direction=1)               # {'P': ..., 'winding': ...}
```

The same functions work for magnons and phonons: the metric η enters the overlaps. For a magnon Chern band, the
winding equals the Chern number (tests).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Liu–Wakabayashi |
|---|---|---|
| Chern number of the filled band | 0 | 0 |
| (P_x, P_y), v = 0.3 < w = 1 | (0.5, 0.5) | (½, ½) |

## Try next

* Swap v and w (intracell 1, intercell 0.3): the trivial phase, P = (0, 0).
* A chain: `a1 = [1, 0]`, two sites, and a grid (N, 1) from Python. This gives the Zak phase 0 or π of the SSH chain,
  and with a staggered potential (Rice–Mele) the continuous polarization behind Thouless pumping.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_20_bands.png)
<!-- /figures -->
