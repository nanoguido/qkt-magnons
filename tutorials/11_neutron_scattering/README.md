# 11 · Inelastic neutron scattering

**Goal:** compute the neutron intensity map I(q, ω) of a magnet from its input file and compare it with the closed
spin-wave structure factor.

**Physics.** A neutron that loses energy ω and momentum q creates one magnon. In linear spin-wave theory each magnon
branch is a sharp line at ε(q) whose weight is the transverse spin structure factor. For the square-lattice
antiferromagnet both are closed formulas: ε = 4JS√(1−γ²) and S^xx = S^yy = (S/2)√((1−γ)/(1+γ)),
γ = (cos q_x + cos q_y)/2.

**Publication:** P. W. Anderson, Phys. Rev. **86**, 694 (1952) (dispersion); the one-magnon structure factor as in
A. B. Harris *et al.*, Phys. Rev. B **3**, 961 (1971). S = 1/2, J = 1.

## Run

```bash
qkt check tutorials/11_neutron_scattering/input.toml
qkt run tutorials/11_neutron_scattering/input.toml -o results/tutorial_11      # about 1 s
python tutorials/11_neutron_scattering/check.py
```

Output: `experiment_1_neutron.json` (path coordinate `x`, `ticks`, `omega`, `intensity[q][ω]`) and
`experiment_1_neutron.png`.

## What to look at

* `[model] bdg = true`: the structure factor needs the BdG basis with the local spin frames.
* `[units]`: every `[[experiment]]` needs physical units. Here 1 meV = J; `length_A` only enters a form factor.
* `[[experiment]]`: the path (Cartesian q, inverse lattice units), the energy window, the resolution `fwhm` and `T`
  in kelvin. Add `ion = "Cu2+"` to include the magnetic form factor.
* The intensity is |F|² Σ_ab (δ_ab − Q̂_aQ̂_b) S^ab. For an in-plane Q (and S^zz = 0) this is (2 − |Q̂|²) S^xx = S^xx, so the
  area of each line is the closed weight above. The weight diverges at M = (π, π) (the ordering vector) and the
  energy goes to zero at Γ and M.

## Comparison with the publication (`check.py`)

The check integrates each energy cut: area = line weight, mean energy = ε(q), first moment = 2JS²(1−γ).

| q | ε, Qinetic = closed | weight, Qinetic = closed |
|---|---|---|
| (π, 0) | 2 | 0.25 |
| (π/2, 0) | 1.73205 | 0.144338 |
| (π, π/2) | 1.73205 | 0.433013 |

On 166 path points (0.3 < ε < 2.7) the largest errors are 2e-6 (energy) and 6e-6 (weight), set by the
energy grid. The zero-point reduction ΔS = 0.197 (Anderson) is a zone average and is checked in
`benchmarks/anderson1952_square_afm_neutron`, not by this input file.

## Try next

* `T = 10.0` (K, with J = 1 meV): thermal factor 1 + n_B; the map gains weight at low energy.
* `ion = "Cu2+"`: the form factor reduces the intensity at large |Q|.
* The 120° order of the triangular antiferromagnet: copy `benchmarks/mourigal2013_triangular_neutron/model.toml`
  (spins given by `angles`), add `[units]` and the same `[[experiment]]` table along Γ–K–M–Γ.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_11_bands.png)

**`experiment_1_neutron.png`**: virtual experiment 1 (neutron)

![virtual experiment 1 (neutron)](../../docs/images/tutorial_11_experiment_1_neutron.png)
<!-- /figures -->
