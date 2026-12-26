# 23 · Spin-resolved polarization: a nonrelativistic multiferroic chain

**Goal:** compute the charge and spin dipoles of electrons coupled to antiferromagnetic moments, with no spin-orbit
coupling.

**Physics.** In the antiferromagnetic Rice–Mele (AFM-RM) chain, electrons hop on a dimerized chain and feel two
antiparallel local moments per cell through the s-d exchange Δ. S^z is conserved, and each spin is a Rice–Mele
chain with staggered potential ±(Δ + V) for spin up and ∓(Δ − V) for spin down.
* **V = 0:** PT symmetry makes P↑ = −P↓. There is no charge dipole, but there is a spin dipole P↑ − P↓, odd in Δ.
* **V ≠ 0:** a charge dipole P_e = P↑ + P↓, odd in V. The system is a multiferroic.
* **One electron per cell, with Δ·V > v·w:** only the majority-spin band is filled. The magnetization is quantized
  to ½ ħ per cell and P_e = P↑.

**Publication:** G. Saez, M. A. Castro, S. Allende and A. S. Nunez, PRL **131**, 226801 (2023), Eq. (4).

## Run

```bash
qkt check tutorials/23_spin_resolved_polarization/input.toml
qkt bands tutorials/23_spin_resolved_polarization/input.toml -o results/tutorial_23
python tutorials/23_spin_resolved_polarization/check.py results/tutorial_23
```

## Input

* Each orbital is a (site, spin) pair. Two orbitals at the same position give a spinful site: A↑, A↓, B↑, B↓.
* `[charges] sz = [0.5, -0.5, 0.5, -0.5]` declares the spin.
* `qkt check` and `topology.json` resolve the polarization of the filled bands by every charge of the model with
  more than one value (`polarization_by_charge`). From Python: `AN.polarization_by_charge(g, "sz")`.

## Comparison (`check.py`)

| quantity | check |
|---|---|
| P↑, P↓ | a 2×2 Rice–Mele chain written in check.py: Berry phase plus intracell positions |
| V = 0 | P_e = 0; P_s ≠ 0, odd in Δ |
| V ≠ 0 | P_e ≠ 0, odd in V |
| one electron per cell | magnetization ½, P_e = P↑ |

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_23_bands.png)
<!-- /figures -->
