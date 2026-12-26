# 24 · A two-dimensional topological multiferroic

**Goal:** the 2D version of tutorial 23. Here the spin polarizations are quantized by symmetry, and breaking
inversion releases a charge dipole and a spin dipole.

**Physics.** The 2D SSH lattice of tutorial 20 has intracell hopping w and intercell hopping u. Add:
* antiferromagnetic local moments through the s-d exchange Δ, in a checkerboard;
* a checkerboard potential V_s;
* a potential V_d^y alternating between rows.

Each spin is a 2D Rice–Mele model. With V_d = 0, inversion quantizes the polarization of the lowest band of each
spin: P↑ = P↓ = (½, ½) for |u| > |w|, and (0, 0) otherwise. So P_e and P_s vanish mod 1. V_d breaks inversion, and
P_e and P_s become nonzero.

**Publication:** P. Vergara, G. Saez, M. A. Castro, S. Allende and A. S. Nunez, "Emerging Topological Multiferroics
from the 2D Rice-Mele Model", Research Square preprint (2024), doi:10.21203/rs.3.rs-3971057/v1. Eq. (2), Figs. 3, 5.

## Run

```bash
qkt check tutorials/24_2d_multiferroic/input.toml
qkt bands tutorials/24_2d_multiferroic/input.toml -o results/tutorial_24
python tutorials/24_2d_multiferroic/check.py results/tutorial_24
```

## Input

```toml
[polarization]
charge = "sz"            # a conserved charge of [charges]
bands_per_sector = 1     # the lowest band of each spin
```

The spin-up and spin-down bands overlap in energy, so no chemical potential fills exactly "the lowest band of each
spin". `[polarization]` diagonalizes H block by block, one block per spin, and follows the lowest bands of each
block. In `topology.json` the result is under `polarization_per_sector`.

Convention: site 1 is top left, 2 top right, 3 bottom left, 4 bottom right. Orbital = 2 (site − 1) + (0 up,
1 down). The intercell bonds of the bottom row go to the top row of the cell below.

## Comparison (`check.py`)

| quantity | Qinetic | check |
|---|---|---|
| P↑, P↓ (x, y) at V_d^y = 2.5 | Wilson loop | 4×4 Bloch H written in check.py |
| V_d = 0, \|u\| > \|w\| | (½, ½) | Fig. 5(c) |
| V_d = 0, \|u\| < \|w\| | (0, 0) | Fig. 5(c) |
| V_d^y = 2.5 | P_e = (0.07, 0.34), P_s = (0.16, 0.01) | Fig. 3: nonzero, odd in V_d |

## Try next

The paper's spin-polarized corner states come from a 14×14 flake with open edges. That needs finite fermionic
systems, which are not in Qinetic yet.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_24_bands.png)
<!-- /figures -->
