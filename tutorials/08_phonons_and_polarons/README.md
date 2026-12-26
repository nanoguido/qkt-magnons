# 08 · Phonons and magnon polarons

**Goal:** add phonons to a magnet, couple them to the magnons, and find the Chern numbers of the hybrid bands.

**Physics.** Where a magnon branch crosses a phonon branch, a magnetoelastic coupling opens an anticrossing. The
hybrid bands (magnon polarons) can carry Chern numbers although neither magnons nor phonons do alone. Whether the
magnon lies above or below the phonon at X and at M fixes |C| = 0, 1 or 2.

**Publication:** G. Go, S. K. Kim and K.-J. Lee, PRL **123**, 107201 (2019), Eqs. (1)-(4), (14)-(19) and Fig. 1(b):
square ferromagnet, S = 3/2, ħω₀ = 10 meV, here J = 2.5 meV and H_eff = 2 meV (the |C| = 2 phase).

## Run

```bash
qkt check tutorials/08_phonons_and_polarons/input.toml
qkt bands tutorials/08_phonons_and_polarons/input.toml -o results/tutorial_08      # about 1 s
python tutorials/08_phonons_and_polarons/check.py
```

## What to look at

* `[phonons]` (masses, `directions = "z"`: flexural modes only), `[[force]]` (springs) and `[[magnetoelastic]]`
  (one 3 × 3 block Λ per bond: rows are spin components, columns displacements). Together they make one bosonic
  BdG model, solved by the same engine as magnons.
* `bands.png`: the magnon branch (gap H_eff at Γ) and the acoustic phonon (zero at Γ) cross between Γ and X and
  between M and Γ; the coupling opens both crossings.
* `topology.json`: Chern numbers ±2. The coupling Λ = 2.5 is larger than the benchmark's 0.6 on purpose: the
  phase does not depend on it, and wider anticrossings let the Chern sum converge on the 60 × 60 grid.

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Go, Kim and Lee (2019) |
|---|---|---|
| bands at Γ, X, M (coupling vanishes) | 0, 2; 17, 20; 28.28, 32 (to 1e-12) | Eqs. (1)-(2) |
| \|C\| of the two polaron bands | 2, 2 (opposite) | ½[−sgn d_z(Γ) + 2 sgn d_z(X) − sgn d_z(M)] = 2 |

The index is the paper's two-band d-vector model, with d_z = ω_m − ω_p. The whole phase diagram, and where its
C = 2 ↔ 0 boundary differs from the figure, is in `benchmarks/go2019_magnon_polarons`.

## Phonons alone

`examples/phonons_hbn.toml` is an hBN-like honeycomb monolayer (two masses, `[model] hamiltonian = "phonons"`):

```bash
qkt check examples/phonons_hbn.toml      # zero modes at k = 0 (acoustic), all Chern numbers 0
qkt run examples/phonons_hbn.toml -o results/phonons_hbn      # about 10 s
```

Three acoustic branches vanish at Γ (the grid is shifted off k = 0). Without a field-like term the phonons keep
time reversal: the Chern numbers are 0 and the thermal Hall conductivity (`hall` in `bulk.json`) is zero to
machine precision (~1e-16), while κ_xx/τ (`drude_xx`) is finite.

## Try next

* `J = -1.0`, `Bz = 4.0`: the magnon lies below the phonon at both X and M (here only at X); |C| = 1.
* `J = -4.2`, `Bz = 7.0`: the magnon lies above the phonon at both X and M; C = 0.
* Add `[calculation]` and `[bulk]` (as in tutorial 02) for the thermal Hall effect of the magnon polarons
  (`examples/square_fm_magnon_polarons.toml`).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_08_bands.png)
<!-- /figures -->
