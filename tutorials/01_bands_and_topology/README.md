# 01 · Bands and topology

**Goal:** describe a magnet in a text file, look at its magnon bands and find their Chern numbers.

**Physics.** A honeycomb ferromagnet has two magnon bands that touch at the K points (a Dirac cone). A
Dzyaloshinskii-Moriya interaction (DMI) on the next-nearest-neighbour bonds opens a gap there. The two bands then
carry opposite Chern numbers, and this is the origin of the thermal Hall effect of tutorial 02.

**Publication:** S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016), Fig. 2: S = 1/2, J = 1, J′ = D = 0.1 J,
h = 0.1 J.

## Run

```bash
qkt check tutorials/01_bands_and_topology/input.toml
qkt bands tutorials/01_bands_and_topology/input.toml -o results/tutorial_01
python tutorials/01_bands_and_topology/check.py
```

`qkt check` prints the neighbour shells, checks that the order is stable, and gives the gap and the Chern numbers.
`qkt bands` writes `bands.png`, `bands.csv` (the data) and `topology.json`.

## What to look at

* `input.toml`: the lattice (two vectors, two sites), the order (`spins = [1, 1]`) and one table per interaction.
  The package writes the exchange as +J S_i·S_j, so the ferromagnetic J of the paper enters with a minus sign.
* The gap at Γ is the field, h = 0.1; the gap at K is 6√3 DS ≈ 0.52.
* Chern numbers ∓1. Their sign depends on the orientation of the DMI vectors; the paper's own frame is ambiguous
  (see `benchmarks/owerre2016_honeycomb_fm/README.md`). The sign that matters, that of κ_xy, is fixed in tutorial 02.

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Owerre (2016) |
|---|---|---|
| bands on the path | Eq. (4) to 4e-15 | Eq. (4) |
| gap at Γ, at K | 0.1, 0.519615 | h, 6√3 DS |
| \|C\| of the two bands | 1, 1 (opposite) | 1, 1 (opposite) |

## Try next

* Set `D = 0.0`: the bands touch at K and `qkt check` reports that the Chern numbers are not defined.
* Change the sign of `D`: the Chern numbers flip.
* Replace the lattice by `type = "kagome"` (three bands; tutorial 04).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_01_bands.png)
<!-- /figures -->
