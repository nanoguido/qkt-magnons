<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/final/qinetic_logo_dark.svg">
    <img src="docs/logo/final/qinetic_logo_light.svg" alt="Qinetic: quasiparticle responses, clear, comparable, open" width="600">
  </picture>
</p>

# Qinetic

**Quasiparticle responses — clear, comparable, open.**

Heat, spin, charge and light responses of quasiparticles from quantum kinetic theory: magnons in collinear and
non-collinear magnets, phonons, magnon-phonon hybrids, electrons and superconductors (any fermion, with or without pairing) and any quadratic
boson model. Describe the system in a
plain-text file (lattice, spins or masses, interactions) and choose the responses you want. `qkt` builds the
Hamiltonian, solves the quantum kinetic equation order by order and writes tables, figures and the provenance of
every number. Published results reproduced by the package are collected in `benchmarks/`.

| | what you get |
|---|---|
| **Models** | commensurate multilayers (stacking, sliding, interlayer couplings by distance); uniform strain (deformed lattice, couplings following the bond lengths); spins on any 2D lattice with a basis: collinear or non-collinear orders (BdG); general exchange tensors (XXZ, Kitaev, Gamma, Gamma', DMI), several single-ion anisotropies, fields; ground states by global minimization (spin-flop, canted phases). Or harmonic phonons from masses and force constants (Raman spin-phonon term: phonon Chern bands, phonon Hall, phonon angular momentum), or any quadratic boson model given by its hoppings and pairings |
| **Thermal transport** | linear and second order in the temperature gradient: thermal Hall, spin Nernst, Drude, Berry-curvature dipole, intrinsic (quantum-metric) terms; statistical drive or Luttinger's gravitational potential |
| **Geometries** | bulk, ribbons, tori and flakes with the real temperature on every site (no gradient expansion); flakes with the order relaxed site by site |
| **Local heating** | the heat a laser spot deposits, solved self-consistently on the lattice for both domains; harmonics of the second-order response around a spot (three-fold trefoil, strain dipole); the continuum pattern of a heated membrane |
| **Collisions** | constant tau, energy-dependent tau(eps) (Gilbert), Kubo-Mori local equilibrium, an energy-conserving magnon-magnon channel |
| **Light** | absorption and DC (shift and injection) photocurrents of spin or heat |
| **Electrons** | `statistics = "fermi"` with a chemical potential: Hall and longitudinal conductivity in an electric field (quantized σ_xy of Chern insulators), thermal transport (Wiedemann–Franz), the nonlinear Hall effect (Berry curvature dipole); tutorials 18–19. Superconductors (`[[pairing]]`): Bogoliubov–de Gennes bands, Majorana number and end modes, Andreev conductance; tutorial 28. Floquet driving with light (`[floquet]`) for any model without pairing; tutorial 29. Majorana nanowires and Josephson junctions (tutorial 30), self-consistent Hubbard mean field: BCS, Stoner, Néel (`[meanfield]`, tutorial 31), multi-terminal Hall bars (`[hallbar]`, tutorial 32) |

**New in 0.6 (unreleased):** the package is now called Qinetic (`import qinetic`; `import qktmag` still works);
virtual experiments from the input file (`[[experiment]]`), magnon-phonon hybrids, multilayers with sliding, uniform
strain; the input file is checked for unknown keys ("did you mean ...?") and every output folder carries a copy of
the input and a `meta.json` with the code version and the conventions. See `CHANGELOG.md`.

The method and its conventions are those of G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Zero-field nonlinear magnon
thermal Hall effect in PT-symmetric antiferromagnets* (2026). The test suite reproduces the numbers of that paper
(its intrinsic-sector and symmetry tables).

## Install

```bash
git clone https://github.com/nanoguido/qinetic.git
cd qinetic
pip install -e .            # Python >= 3.9; installs numpy, scipy, matplotlib (and tomli on Python < 3.11)
```

## Quick start

```bash
qkt check examples/afm_honeycomb.toml    # model summary: neighbour shells, magnon gap, stability
qkt bands examples/afm_honeycomb.toml    # magnon bands -> results/afm_honeycomb/bands.png
qkt run   examples/afm_honeycomb.toml    # all calculations in the file -> results/afm_honeycomb/
```

Each run writes `bulk.json`, `bulk_<observable>_<drive>.csv`, `ribbon.json`, `flake.json`, `light.json` (whichever
are requested) and the figures (`.png` and `.pdf`); `qkt bands` also writes `bands.csv`. Every output folder gets a
copy of the input (`input.toml`) and `meta.json` (code version and commit, machine, date, units and normalisation).
Heat is drawn in orange, spin in blue and light in green.

Misspelled tables or keys are reported (`warning: [field]: unknown key 'bz' (did you mean 'Bz'?)`), and errors are
one line; `--debug` shows the full traceback, `qkt --version` the version.

## The input file

Plain text in [TOML](https://toml.io) format; `#` starts a comment. A complete example:

```toml
[model]
name = "Neel AFM, honeycomb"
S = 1.0
quantum_anisotropy = true          # K (S^z)^2 -> -K (2S-1) n ; false: classical -2 K S n

[lattice]
a1 = [1.7320508075688772, 0.0]     # primitive vectors (a1 along x for ribbons and flakes)
a2 = [0.8660254037844386, 1.5]
sites = [[0.0, 0.0], [0.0, -1.0]]  # basis positions
spins = [1, -1]                    # collinear order: +1 up, -1 down (along z)

[[interaction]]                    # one table per interaction
type = "heisenberg"                # J S_i.S_j, J > 0 antiferromagnetic
J = 1.0
shell = 1                          # n-th neighbour shell (found automatically from the lattice)

[[interaction]]
type = "dmi"                       # D nu_ij z.(S_i x S_j)
D = 0.3
shell = 2

[anisotropy]
K = -0.1                           # K (S^z)^2 on every site (or a list, one value per site); K < 0 easy axis

[field]
Bz = 0.0                           # -Bz S^z (energy units), or a list per site

[calculation]
temperatures = { start = 0.2, stop = 2.0, num = 10 }   # or a number, or a list

[bulk]
N = 120                            # k grid N x N, or [N1, N2] (e.g. [N, 1] for a chain)
observables = ["heat", "spin"]
drives = ["gradient"]              # and/or "force", "zeeman" (field gradient, linear order)
orders = [1, 2]
tau = [1.0, 5.0]                   # optional: also sum_n tau^n kappa^(n)

[output]
folder = "results/afm_honeycomb"
plots = true
```

### Interactions

| key | meaning |
|---|---|
| `type` | `"exchange"` (general 3x3 tensor, see below), or the shortcuts `"heisenberg"` (value `J`) and `"dmi"` (value `D`, out-of-plane component; `Dp` in plane) |
| `shell = n` | all bonds of the n-th neighbour shell |
| `bonds = [[i, j, n1, n2], ...]` | explicit bonds from site `i` in cell 0 to site `j` in cell `n1 a1 + n2 a2` (each bond once) |
| `direction = [dx, dy]` | keep only bonds parallel to this vector (e.g. a strain on one bond direction) |
| `sites = [i, ...]` | keep only bonds whose two ends are in this list |

**General exchange.** `type = "exchange"` puts a 3x3 tensor `S_i^T J_ij S_j` on every selected bond:

```toml
[[interaction]]                 # crystal frame: XXZ and single components
type = "exchange"
shell = 1
J = 1.0                         # J (SxSx + SySy) + Jz SzSz
Jz = 0.8
# Jxy = 0.1, ...                # any of Jxx ... Jzz sets one component

[[interaction]]                 # Kitaev materials: cubic frame, bond type x, y, z from the bond direction
type = "exchange"
frame = "kitaev"                # c = z = [111]; theta_z = angle of the z axis projection (default 0: z bonds along y)
shell = 1
J = -0.1
K = -1.0                        # K S^g S^g
Gamma = 0.5                     # Gamma (S^a S^b + S^b S^a)
Gamma_p = -0.02                 # Gamma' (S^a S^g + S^g S^a + S^b S^g + S^g S^b)

[[interaction]]                 # explicit tensors (crystal frame), each bond once
type = "exchange"
bonds = [[0, 1, 0, 0,  1.0, 0.1, 0.0,  -0.1, 1.0, 0.0,  0.0, 0.0, 0.9]]
```

The antisymmetric part of a tensor is a DMI, `D.(S_i x S_j) = S_i^T [D]_x S_j`. On a shell each physical bond
appears from both ends; the tensor given is used on the bond oriented with `d_x > 0` (or `d_x = 0`, `d_y > 0`) and its
transpose on the reversed one. `frame = "kitaev"` works on the three bond directions of honeycomb and triangular
lattices. Any `exchange` term uses the BdG builder. `examples/kitaev_honeycomb.toml`: the polarized Kitaev magnet in a
[111] field, with magnon Chern numbers -+1 (McClarty *et al.*, a test) and a thermal Hall effect.

**Quadratic models without spins.** `[model] hamiltonian = "quadratic"` takes the one-body terms directly, for any
boson with a quadratic Hamiltonian (phonons in the `(a, a†)` basis, cavity photons, hybrids, magnons written by hand):

```toml
[model]
hamiltonian = "quadratic"       # "spins" (default) | "quadratic" | "phonons"
statistics = "bose"             # or "fermi" (hamiltonian = "quadratic"; mu = chemical potential)

[[onsite]]                      # eps a†_i a_i
site = 0
eps = 4.0

[[hopping]]                     # t a†_i a_j(R) + h.c.,  [i, j, n1, n2, re, im]  (each bond once)
bonds = [[0, 1, 0, 0, -1.0], [0, 0, 1, 0, 0.0, 0.1]]

[[pairing]]                     # Delta a†_i a†_j(R) + h.c.  (Bogoliubov; switches to the BdG basis)
bonds = [[0, 1, 0, 0, 0.2, 0.0]]

[charges]                       # tracked densities, one number per site; "spin" enables the spin observables
number = [1, 1]
```

No order is given in `[lattice]`. Tests write the magnon Hamiltonians of the ferromagnet (complex hoppings) and of
the Néel antiferromagnet (pairing) as quadratic models and recover their thermal Hall and second-order coefficients.
`examples/bosons_quadratic.toml`: honeycomb bosons with a Haldane phase and pairing.

**Phonons.** `[model] hamiltonian = "phonons"` builds harmonic phonons from masses and force constants and runs
them through the same engine (a bosonic BdG problem in the basis `a = (sqrt(w0) q + i pi / sqrt(w0)) / sqrt(2)`,
`q = sqrt(m) u`, whose frequencies do not depend on `w0`):

```toml
[model]
hamiltonian = "phonons"

[phonons]
masses = [1.0, 1.3]             # one per site
directions = "xyz"              # displacements kept: "xyz", "xy" (in plane) or "z" (flexural)

[[force]]                       # springs on a shell (or bonds, direction, sites filters as for interactions)
shell = 1
longitudinal = 1.0              # k_L (e.du)^2
transverse = 0.3                # k_T (e_perp.du)^2, in plane
out_of_plane = 0.2              # k_Z (z.du)^2
# or explicit blocks: bonds = [[i, j, n1, n2, 9 components of Phi_ij]]
```

The on-site blocks follow from the acoustic sum rule; the acoustic branches vanish at k = 0 and the k grids are
shifted. Phonons carry heat (no spin charge). Tests: the square-lattice dispersion is exact; for an hBN-like
monolayer (no inversion) time reversal forbids the thermal Hall effect and the tau^2 and tau^0 second-order terms,
C3 forbids the Berry-curvature dipole, and a uniaxial strain opens it (`examples/phonons_hbn.toml`).

**Magnon-phonon hybrids (magnon polarons).** A spin model with `[phonons]`, `[[force]]` and `[[magnetoelastic]]`
tables couples spin waves and lattice vibrations through a term linear in both, `dS_i^T Lambda_ij(R) u_j(R)`.
Here `dS` is the transverse spin fluctuation in the local frame of each spin and `u` the displacement. The two
species become one boson in the joint basis `(a, b, a†, b†)`, with metric `diag(1, ..., -1, ...)`, and the whole
engine applies unchanged:

```toml
[[magnetoelastic]]              # [i, j, n1, n2, Lambda: rows = spin x y z, columns = displacement x y z]
bonds = [[0, 0, 1, 0,   0, 0, 0.1,   0, 0, 0,   0, 0, 0], ...]
```

The term linear in `u` alone is a static force; the lattice is assumed relaxed. `S^z` is no longer conserved by
itself, because spin angular momentum goes to the lattice. Tests:

- without coupling, the spectrum is the union of the two;
- the coupling opens the crossings;
- with one crossing ring, the hybrid bands carry Chern numbers -+1 and a thermal Hall effect appears that the
  uncoupled magnet lacks (Go, Kim and Lee, PRL 123, 107201 (2019));
- with two rings, the contributions cancel.

Example: `examples/square_fm_magnon_polarons.toml`.

**Strain.** A `[strain]` table deforms the lattice uniformly, `r -> (1 + eps) r` (sites, lattice vectors and
therefore the Brillouin zone), and every coupling follows the new length of its bond:

```toml
[strain]
uniaxial = 0.01        # stretch along `angle` (degrees from x) with Poisson contraction
angle = 90
poisson = 0.16
# tensor = [[exx, exy], [exy, eyy]],  biaxial = e,  shear = exy  (they add up)

[[interaction]]
type = "heisenberg"
shell = 1
J = 1.0
strain_exponent = 3.0  # J(d) = J (d0/d)^3   (Bloch's rule for superexchange: about 10)
# strain_decay = 3.37  # J(d) = J exp[-b (d/d0 - 1)]   (graphene hopping)
```

Bonds are chosen on the undeformed lattice (`shell`, `direction`, the Kitaev bond types keep their meaning); a
coupling without `strain_exponent` or `strain_decay` keeps its value. Phonon springs take `gruneisen = g`,
`k(d) = k (d0/d)^(2g)` (the springs act around the strained positions, without the tension terms of an anharmonic
potential); quadratic models take the same keys in `[[hopping]]` and `[[pairing]]`. The symmetry analysis sees the
deformed model: uniaxial strain along y removes C3 and keeps M_y. `examples/afm_honeycomb_strain.toml`: with 1%
strain the trefoil of the heater acquires a dipole `c1 ~ 0.07 c3`, odd in the strain. Tests: bond lengths and
couplings, phonon frequencies scale as `(1 + e)^(-g)` under biaxial strain, the dipole is odd in the strain.

**Multilayers: stacking and sliding.** A `[layers]` table stacks the monolayer of `[lattice]` (same Bravais
lattice, no supercell):

```toml
[layers]
number = 2
stacking = "AB"                 # "AA", "AB" (Bernal), "ABC", ... or shifts = [[sx, sy], ...] per layer
interlayer_distance = 2.0
sliding = [0.0, 0.3]            # rigid in-plane shift of the layers above the first
spins = [[1, -1], [-1, 1]]      # order of each layer (default: the monolayer order in every layer)

[[interaction]]                 # intralayer: the monolayer couplings, copied to every layer
type = "heisenberg"
shell = 1
J = 1.0

[[interaction]]                 # interlayer: every pair within a 3D cutoff
type = "heisenberg"             # or "exchange" (crystal frame)
layers = [0, 1]
cutoff = 2.6
J = 0.05                        # value at d0 = interlayer distance
decay_length = 0.33             # J(d) = J exp[-(d - d0)/decay_length]  (or strain_decay, strain_exponent)
```

Sites gain a height and a layer index (site i of layer l is `i + l n_monolayer`), so the horizontal mirror and
inversion act on the multilayer. Phonons take interlayer central springs (`[[force]]` with `layers`, `cutoff`,
`longitudinal`); quadratic models interlayer hoppings (`[[hopping]]` with `layers`, `cutoff`, `t`). Per-site values
(anisotropy, field, masses, charges, onsite energies) refer to the monolayer and are copied to every layer. Tests:
decoupled layers add up; one layer is the monolayer; antiparallel Néel layers restore inversion and remove the
trefoil; sliding breaks C3; the compensated AB bilayer has a zero-field magnon thermal Hall effect
(`examples/afm_bilayer_sliding.toml`) and obeys the symmetry zeros.

**DMI orientation.** With `shell`, the sign `nu_ij = ±1` of each bond follows the Kane–Mele convention:
`nu_ij = sign[(d1 × d2)_z]`, where `d1, d2` go from `i` to the common nearest neighbour and from there to `j`. If a
bond has no unique common neighbour, give the signs explicitly: `bonds = [[i, j, n1, n2, nu], ...]`.

**Predefined lattices.** Instead of `a1`, `a2` and `sites` you can write `type = "square"`, `"square_neel"`
(two-site checkerboard cell), `"triangular"`, `"honeycomb"`, `"kagome"` or `"lieb"`, with the nearest-neighbour
distance `a` (default 1); the order of `spins` follows the sites listed in `qkt check`:

```toml
[lattice]
type = "kagome"                    # sites A, B, C; a1 along x
spins = [1, 1, 1]
```

`qkt bands` follows Gamma-M-K-Gamma for hexagonal lattices and Gamma-X-M-Gamma for square ones. The automatic DMI
signs (Kane-Mele rule through the common nearest neighbour, or the bond's own equilateral triangle) work for kagome
(also breathing kagome), honeycomb and Lieb; where a bond has two common neighbours (square lattice) give the
signs explicitly.

**Degenerate and flat bands.** Bands closer than `degen_tol` (kagome and Lieb flat bands touching a dispersive
band) are treated as one multiplet: the orbital moment and the Berry curvature are averaged over it (the
gauge-invariant part), and `analysis.chern_numbers` gives the band Chern numbers when the bands are isolated.

**Collinear order.** With `spins = [1, -1, ...]` the spins are along ±z and every term conserves the total S^z, so
the magnon Hamiltonian is written in the reduced Nambu basis `(a_up, b†_down)` without doubling. `qkt check` stops if
the order you give is not stable for the interactions (the magnon Hamiltonian must be positive).

**Non-collinear order.** Give the direction of every spin instead, as 3-vectors or as `[theta, phi]` in degrees:

```toml
[lattice]
type = "kagome"
angles = [[90, 0], [90, 120], [90, 240]]   # or directions = [[1, 0, 0], ...]
relax = true                               # relax to the nearest classical stationary point (e.g. an umbrella)

[[interaction]]
type = "dmi"
D = 0.06                                   # out of plane (automatic signs)
Dp = 0.05                                  # in plane: Dp z x (r_j - r_i) of the basis sites (jarosite type)
shell = 1
```

Each spin gets a local frame {e1, e2, e3 = n}; with n^1 = e^-/sqrt2, n^2 = e^+/sqrt2, n^3 = e3 a bond becomes
`S_i^T J S_j = calJ^ab_ij S~^a_i S~^b_j`, `calJ^ab_ij = n^a_i . J_ij . n^b_j`, and Holstein-Primakoff to quadratic
order gives a bosonic BdG Hamiltonian for `(a_k, a†_-k)` (`src/qinetic/noncollinear.py`). The exchange tensor is
`J 1 + [D]x`; anisotropy `K (S.u)^2` takes `axis = u` (per site or global) and the field a vector `B`.
`qkt check` verifies that the directions are a classical stationary point (the linear terms vanish) and that the
order is stable. Goldstone modes at k = 0 are allowed: the k grids are then shifted by half a step. The spin
current is that of `spin_axis` (default z), which is not conserved in a non-collinear order (no spin
magnetization, so the spin Hall coefficient is reported only before the magnetization correction).
`[model] bdg = true` runs a collinear model through the same builder; it reproduces the reduced basis exactly (a test).
Ribbons, tori and flakes work for non-collinear models too (the BdG blocks act between cells as in the
collinear case; a test checks that a collinear order gives identical finite-geometry results through both
builders). Cutting a non-collinear order usually leaves the edge spins off their classical stationary point (a
missing neighbour no longer balances the torque): `qkt` then warns, and the edge region is only approximate while
the interior is unaffected. In a flake the spin outputs are `nan` when S^z is not conserved; energy currents and
the heat current through the central cut are always available; the spin accumulation per site,
delta <S_i . spin_axis>, is defined in every case.

**Light on non-collinear orders.** Light couples through the Aharonov-Casher phase of the moving moments, which
rotates the spins of each bond about d_ij x E, i.e. about z for an in-plane field (Meier and Loss 2003):
`J_ij(A) = R_z(A.d/2) J_ij R_z(A.d/2)`. The engine uses `dK/dA` and `d2K/dA2` of this Hamiltonian; for a collinear
order they reduce to the minimal coupling `K(k + A)` of the reduced basis (a test). In a non-collinear order the
rotation can also create single magnons (an electromagnon at k = 0, e.g. the breathing kagome lattice); `qkt run`
reports its strength, but the bilinear theory keeps only two-magnon processes.

**Field sweeps and several anisotropies.** Several single-ion terms go in `[[anisotropy]]` tables (e.g. an easy axis z
and a weaker easy axis x, which fixes the plane of a spin-flop and removes the Goldstone mode of the canted phase).
`relax = "global"` in `[lattice]` takes the lowest classical state among several starting points (the order given,
uniform states, random states), so one input follows the order from the Néel state through the spin-flop to
saturation as the field changes (`examples/afm_honeycomb_field.toml`; a test checks the two-sublattice spin-flop and
saturation fields). Only orders that fit in the magnetic cell given are found.

**Orders relaxed site by site.** In a flake (`[flake] relax_order = true`, optionally `radius = R` for a disk) the
classical order is relaxed spin by spin with free edges before the spin-wave expansion (`realspace.RelaxedFlake`):
edge spins cant differently from the bulk (near the spin-flop the edges flop first), and the spin-wave Hamiltonian
is built in the local frame of every site. The edges are physical free edges (a site with missing bonds has a
smaller exchange field), unlike `Flake`, which keeps the bulk on-site energy on every site.

### Calculations

| table | keys |
|---|---|
| `[bulk]` | `N`, `observables` (`heat`, `spin`), `drives` (`gradient`, `force`, `zeeman`: field gradient, linear order), `orders` (`1`, `2`), `transport` (default true), `tau1_magnetization` (default: as `transport`), `tau`, `force_relaxation`, `ordering`, `exact_tau`, `decompose`, `component`, `orbital`, `heater_harmonics` |
| `[ribbon]` | `Ny` (cells across), `Nkx`, `tau` (list), `observables`, `drives`, `force_relaxation`, `profile` (`"linear"` or `"plateau"`), `fade`, `direction` (`"along"` or `"across"`) |
| `[torus]` | `Ny`, `Nkx`, `tau` (list, `0` allowed), `observables` |
| `[flake]` | `Nx`, `Ny`, `tau`, `gradient_axis` (`"x"` or `"y"`), `alpha` (Gilbert), `relax_order`, `radius` |
| `[heater]` | `radius`, `sigma`, `tau`, `alpha`, `local_eq` (`"weyl"`, `"kubo-mori"`), `tau_mm`, `phonon_ratio`, `relax_order`, `Nx`, `Ny` |
| `[units]` | `energy_meV`, `length_A`, `temperature` (`"K"` or `"code"`), `tau_ps`, `gradT_K_per_um`, `phonon_sheet_conductance`, `layer_spacing_A` |
| `[light]` | `omega` (number, list or `{start, stop, num}`), `polarization` (`"x"`, `"y"`, `"sigma+"`, `"sigma-"`; the polarization of the vector potential A of the Aharonov-Casher phase, A = lambda E x z: `"x"` means E along y), `gamma`, `gamma2` (damping of the second-order density matrix; default `gamma`, `2 gamma` in some works), `coupling` (`"ac"`: Aharonov-Casher phase, default; `"zeeman_z"` with `g = [...]` per site: AC field along z through the Zeeman energy; `"striction"` with `striction = [[interaction]-type tables]`: AC electric field through exchange striction, Pi in place of J; for the last two the field is the component pol[0]), `observables`, `N`. Light outputs are densities per unit area (int d^2k/(2 pi)^2), not per cell; `examples/afm_chain_zeeman_light.toml` |
| `[[experiment]]` | `type` and its parameters, see [Virtual experiments](#virtual-experiments) |

* `heater_harmonics = true`: harmonics of the heat the second-order current deposits around a circular spot, from the part of
  the tensor symmetric in all three indices: `c3`, `s3` (the three-fold trefoil and its rotation) and `c1`, `s1`
  (dipoles `d_x lap`, `d_y lap`, which a uniaxial strain opens). With C3 and the mirror only `c3` survives.
* `[heater]`: a disk of radius `radius` heated by a Gaussian spot of width `sigma`, solved self-consistently on the
  lattice, `g_ph (L v)_i - q_i[v] = p_i`: `v` the lattice temperature, `L` the nearest-neighbour Laplacian (phonons)
  with the rim tied to the bath, `q[v]` the energy the magnons hand to the lattice from the full kinetic equation,
  and `g_ph = phonon_ratio x` the magnon conductance. It runs both domains (all spins and the field reversed) and
  writes the even and odd parts of the temperature, the odd part being the three-fold pattern, with its `cos 3phi`,
  `sin 3phi`, `cos phi`, `sin phi` harmonics per ring -> `heater.json`, `heater.png`. Each GMRES product is one
  solution of the kinetic equation (cost ~ (number of sites)^3).
* Relaxation beyond a constant `tau` (flakes, ribbons, tori, heater): every mode relaxes at
  `G_n = 1/tau + 2 alpha |eps_n|` (`alpha`, Gilbert damping), a pair at `(G_n + G_m)/2`; in Python any
  `rate(|eps|)`. `local_eq = "kubo-mori"`: the local equilibrium `exp(-sum_i h_i / T_i)` built from site energies
  `h_i`, with the heat measured by the same `h_i`; drive and probe are then conjugate and the heating map obeys
  Onsager reciprocity for any `tau(eps)` (a test). `tau_mm`: an energy-conserving magnon-magnon channel that relaxes
  towards a magnon temperature fixed by energy conservation on every site (solved by GMRES; a test checks the
  conservation).
* `exact_tau = [1.0, 5.0]`: also the second-order coefficient at these relaxation times without the `tau` expansion
  (statistical drive), in `bulk.json`.
* `decompose = true`: `kappa^(0)` of `component` (default `"x;yy"`) split by its origin, as in the sector table of the
  paper: sectors `do`, `od`, `oo`, `M` of the driven density matrix and the current `W` of the local equilibrium,
  itself split into dispersion, quantum metric and metric dipole; for heat also the geometric split of the whole
  `kappa^(0)` (metric, metric dipole, dispersion, rest), as in Fig. 2(g) -> `bulk_kappa0_sectors_<observable>.csv`.
* Ribbons with `profile = "plateau"`: the slope of `T` is uniform in the central part and fades to zero at the edges
  (`fade` = fraction of the half width on each side), as in Fig. 3 of the paper. With the gradient drive the run also
  gives the equilibrium magnetization profile `M(y)` and its value at the centre (the bulk magnetization).
* `orbital = true`: orbital angular momentum of the magnons (wave-packet self-rotation, Go *et al.*): its Drude
  current and the polarization of each branch by a gradient, `dL = p tau d_aT` -> `bulk_orbital.csv`. With PT the
  two branches carry opposite moments; strain polarizes them oppositely, a field gives a net orbital current.
* Ribbons with `direction = "across"`: the current that crosses the ribbon, along the gradient (`j_y`, compare
  `kappa_{y;yy}`), with the same local current density as the bulk; with armchair edges
  (`examples/afm_armchair_ribbon.toml`) this is the geometry of Fig. 3 of the paper.
* `[torus]`: the ribbon closed along y (no edges) with `T = T0 + (g/q) sin(q y)`. Its net second-order current
  vanishes (a total derivative), and the local coefficient follows from the mean and the `cos 2qy` harmonic of the
  current; at `tau = 0` it is `j^W`, and it converges to the bulk as `(q l)^2` with `l` the mean free path
  (compare `Ny` and `2 Ny`). Curved temperature profiles (torus, ribbon plateau) use the Weyl local equilibrium,
  `[N0(T(y_ij))]_ij` at the midpoint of each pair.
* `ordering = "varshney"` (force drive): the source term of Varshney *et al.* instead of Luttinger's
  `K + {K, psi}/2`; the force's own current is then not added (`transport` applies to the Luttinger ordering).
* `[units]` with `observables` including `"spin"`: spin currents in J/m (hbar per second and metre),
  `physical_spin.csv`.
* Flakes: the run also gives the net spin and heat currents through the central cut, order by order (the energy
  current joins sites up to two bonds apart; both continuity equations hold to machine precision).
* `[units]`: currents per unit width in W/m for a gradient in K/um and relaxation times in ps -> `physical.csv`
  (second-order current, Drude and intrinsic parts, linear current and their ratio; with a phonon sheet conductance
  in W/K, also the coefficient `c` of the transverse temperature difference, `|dT_perp| = c dT_par^2 W / L^2`).
  `temperature = "K"` reads the temperatures of `[calculation]` in kelvin. See `examples/mnps3.toml`.

## Symmetry analysis

```bash
qkt symmetry examples/afm_honeycomb.toml      # -> results/afm_honeycomb/symmetry.txt
```

finds the magnetic point group of the model and applies Neumann's principle to every response tensor, separately
for each power of the relaxation time (time reversal maps tau -> -tau, so an antiunitary operation multiplies
kappa^(n) by (-1)^n). For the Néel antiferromagnet of the paper:

```
magnetic point group: 24 operations  (C3z, My, P', Mz, ...)
heat current, second order (kappa_{c;ab}):
  tau^2: 1 independent (x;xx); x;yy = - x;xx; y;xy = - x;xx      <- the trefoil
  tau^1: all components vanish                                  <- PT
  tau^0: 1 independent (x;xx); x;yy = - x;xx; y;xy = - x;xx
```

The candidate operations are the rotations, mirrors, inversion and the horizontal mirror that map the lattice onto
itself, with and without time reversal; each is checked on the data that define the model (moments, exchange
tensors, single-ion terms and field for spins; masses and force constants for phonons; hoppings and pairings for
quadratic models). For spin models it also finds the **spin point group**, with spin rotations independent of the
lattice, which gives the extra zeros of models whose couplings do not tie spins and lattice completely (the
effective time reversal `Theta = T C2x(spin)` of the antiferromagnet without DMI). Neumann's principle gives what
symmetry allows; the theory can add zeros of its own (the tau^1 term is a Berry-curvature dipole, a vector, which C3
removes even where symmetry would allow a three-fold tau^1 term). A test checks, for several models, that every
component symmetry forbids vanishes in the computed tensors. In Python: `symmetry.magnetic_point_group(model)`,
`symmetry.spin_point_group(model)`, `symmetry.table(ops, "heat", order=2)`, `symmetry.report(ops)`.

## Conventions and units

* `hbar = k_B = 1`. Energies and temperatures are in the unit of the couplings (e.g. J1, or meV); lengths in the unit
  of the lattice vectors.
* Quantities may be written with a unit instead: `J = "2.5 meV"`, `temperatures = ["10 K", "20 K"]`,
  `tau = ["10 ps"]`, `Bz = "2 T"` (Zeeman energy `g mu_B B`, `[units] g`, default 2), `omega = "1.2 THz"`. They are
  converted with `[units] energy_meV`; plain numbers keep their meaning. In `[[experiment]]` tables the plain numbers
  are in the unit of the key name (`width_um`), and `tau = "200 fs"` works for every set-up.
* The full list of tables and keys, with types, defaults and units: [`docs/input_reference.md`](docs/input_reference.md)
  (also `qkt schema`).
* Coefficients are **per unit cell** (densities times the cell area).
* Heat current `j = -kappa grad T` (linear) and `j_c = -sum_n tau^n kappa^(n)_{c;ab} d_aT d_bT` (second order); the
  spin current is the same with `alpha`. Spin is counted in units of `-hbar z`: the spin each magnon removes from the
  order (+1 for a magnon on a spin-up site).
* `n = 2` is the Drude term, `n = 1` the Berry-curvature dipole, `n = 0` the intrinsic term (quantum metric).
* Field-gradient drive (`drives = ["zeeman"]`, linear order): a magnon of spin `q` feels the force `-q grad B`;
  `j = -sigma grad B`. The spin Hall coefficient is `sum rho Omega q^2` (anomalous velocity); the heat coefficient has
  the spin magnetization removed and obeys Onsager, `sigma^heat_xy = T alpha^spin_xy` (a test). Collinear orders only.
* `kappa^(1)` (gradient drive) is the transport coefficient: the curl of the magnetization carried by the tau-linear
  Drude distribution is removed, the counterpart of `dM/dT` at linear order, as in Kondo and Akagi (PRR 4, 013186
  (2022), a benchmark). `tau1_magnetization = false` (`[bulk]`) gives the local tau^1 current instead.
* *Transport* coefficients: at linear order the magnetization current is removed (local coefficient plus `d_T M`). At
  second order the current carried by the local equilibrium itself is included (gradient drive), or the force's own
  current (force drive; for spin only the change of the state, since the spin current operator is not
  corrected).
* Coefficients forbidden by symmetry come out of order `1e-8` at `N = 150`. This is the k-grid error and it falls as
  `N^-4`.
* Relaxation of the force drive: `force_relaxation = "same"` (default) relaxes every order at `1/tau`, as the
  temperature gradient and the Boltzmann equation, so the two drives are compared on equal terms;
  `force_relaxation = "adiabatic"` relaxes order `n` at `n/tau`, the switching-rate convention of Varshney *et al.*, which
  halves the second-order Drude term (`tau^2/2`). For the paper's antiferromagnet at `k_BT = J1`: gradient `0.2026`,
  force `0.5585` (same) or `0.2793` (adiabatic, Eq. (15) of Varshney *et al.*).
* Velocities and light vertices are exact k-derivatives of the Bloch table (`d_ij = R + r_j - r_i`), not finite
  differences: responses that vanish by symmetry (e.g. circular light with C3) are zero to machine precision.
* Near-degenerate bands (avoided crossings much smaller than the band width, e.g. a flat band crossing a dispersive
  one): the series coefficients `kappa^(1)`, `kappa^(0)` are dominated by `1/gap^2` peaks narrower than any k grid and
  do not converge in N (and the expansion needs `tau * gap >> 1` anyway). `qkt run` warns; use `exact_tau = [...]`,
  the response at finite tau (regularized by `1/tau`, written to `bulk_<obs>_exact_tau.csv`).
* Local currents depend on how the current of a pair of sites is assigned to a point. `second_order_exact` uses the
  symmetric (Weyl, pair-midpoint) density; ribbons, tori and flakes assign it to the first site, at that site's
  temperature. `analysis.gradient_expansion` gives the local current `j = sigma T' + mu T'' + kappa T'^2` for any
  profile, exact in tau, in both conventions; the ribbon centre equals its 'site' values exactly. The difference
  (intracell multipoles of the site-resolved currents) is a curl: large without inversion (17x for the breathing
  kagome FM), 0.1 % for the paper's antiferromagnet.
* The second-order transverse local current is a total derivative, `kappa = d mu / dT`, i.e. `j = d/dy [mu(T) T']`:
  no net current around a torus, and the net current through a strip, `I`, is fixed by the edges and is not
  `kappa W`. It is not even universal: for the paper's antiferromagnet (T = 1, tau = 2) `I / (kappa W)` tends to 0.64
  with zigzag edges, 0.07 with the other choice of cell, 0.22-0.49 with an extra on-site term at the edge
  (`Ribbon(..., edge_onsite=(delta, 'row' | 'atom'))`). The linear thermal Hall current, by contrast, is the same for
  every edge (a test): there the edges carry equilibrium magnetization currents, here `mu` is a non-equilibrium
  response. With a linear Hall response the profile also has the slope `d(sigma)/dT * y`.
* `analysis.ribbon_edge_decomposition` makes this exact: for W -> infinity the net current of order n per width is
  the interior coefficient plus `(1/2) d/dT (J_top - J_bottom)` of the edge currents of order n - 1. At first order
  these are equilibrium currents, `-M(T)` for any edge (Qin-Niu-Shi); at second order they are the linear response
  of the edges to grad T, which the bulk does not fix.
* Edge-free signature: around a local heater (`flake_steady(..., profile=...)`) the second-order current deposits
  heat with a three-fold pattern, `q = -(d_x^3 - 3 d_x d_y^2) Phi(T)` with `Phi' = mu`: linear in the heating power
  it measures `mu`, quadratic it measures `kappa = d mu/dT`.
* The edge coefficient is local and measurable at linear order: `realspace.ribbon_finite_q` solves a ribbon with the
  profile `T0 + g y e^{ikx}` (Bloch blocks kx -> kx + k, any k, no supercell), and
  `analysis.edge_coefficient_finite_q` extracts `eps` from the heat deposited next to the edge in quadrature with the
  profile (a thermal grating with lines perpendicular to the edge).
* Ribbons: the centre reaches the bulk value when the ribbon is much wider than the mean free path (the edge channels
  are about `v tau` wide). Increase `Ny` until the centre value stops changing.

## Python use

The analysis tools are in `qinetic.analysis`: `kappa0_sectors`, `kappa0_geometry`, `second_order_exact`, `physical_currents`,
`orbital_moments`, `orbital_response`, `berry_curvature`, `chern_numbers`, `ribbon_magnetization`, `plateau_profile`, `flake_cut_current`,
`heat_harmonics`, `heater_radial` (the three-fold pattern of a heated membrane in the continuum, with the rim held at
`T0`). Local heating of finite pieces is in `qinetic.heater`: `FlakeResponse` (the first-order map from site
temperatures to the heat handed to the lattice, with the Weyl or Kubo-Mori local equilibrium, `tau(eps)` and the
conserving channel), `laplacian` and `heat_balance`. Ground states: `noncollinear.ground_state`, `minimize_spins`;
pieces relaxed site by site: `realspace.RelaxedFlake`.

```python
import numpy as np
from qinetic import config, realspace, heater

cfg = config.load("examples/afm_honeycomb_heater.toml")
disk = lambda r: np.hypot(r[:, 0], r[:, 1]) < 12
fl = realspace.RelaxedFlake(config.model_from_config(cfg), 20, 22, keep=disk)
r = fl.r_sites - [fl.x0, fl.y0]
p = np.exp(-(r ** 2).sum(1) / 18); p /= p.sum()                 # Gaussian spot, sigma = 3
sol = heater.heat_balance(heater.FlakeResponse(fl, T=1.0, tau=1.0), p, ratio=1.0)
print(sol["residual"], sol["v"].max())                          # lattice temperature of one domain
```


```python
from qinetic import config, responses, QKTGrid

model = config.model_from_config(config.load("examples/afm_honeycomb.toml"))
g = QKTGrid(model, N=150)
kappa = responses.second_order(g, T=1.0, observable="heat", drive="gradient")
print(kappa[2][0, 1, 1], kappa[0][0, 1, 1])     # Drude and intrinsic kappa_{x;yy}
```

## Code layout

```
src/qinetic/
  inputs/      config.py          read and validate the TOML file, build the model
  models/      model.py           QuadraticModel and Species: the contract every builder returns
               lattice.py         lattices, presets, neighbour shells
               spins/             collinear.py (reduced basis), noncollinear.py (BdG, ground states)
  engines/     kinetic.py         the quantum kinetic equation on a k grid (QKTGrid)
               statistics.py      Bose and Fermi occupations
               diagonalize.py     para-unitary (Colpa) and unitary diagonalization
               collisions.py      relaxation rates, tau(eps), Kubo-Mori weights
               optics.py          absorption, photocurrents
               responses.py       linear and second-order coefficients, magnetization
  geometries/  realspace.py       ribbons, tori, flakes (Flake, RelaxedFlake)
               heater.py          local heating of finite pieces, collisions, heat balance
  analysis/    tools.py           decompositions, edges, harmonics, continuum heater, units
               literature.py      formulas of other works
  symmetry/    group.py           magnetic and spin point groups of a model
               neumann.py         allowed tensor components per power of tau
  exporters/   tables.py          JSON and CSV
               figures.py         figures (png, pdf)
  cli/         main.py            qkt check | bands | run | symmetry (parse and dispatch)
               runners.py         one function per calculation table of the input file
```

Dependencies go one way: `inputs -> models -> engines -> geometries / analysis -> exporters`, and the command line
only orchestrates. The engines see only the `QuadraticModel` and its `Species` (statistics, metric, charges), so a
new kind of particle needs only a new builder. The flat module names of earlier versions (`qinetic.engine`,
`qinetic.realspace`, `qinetic.config`, ...) still work. In Jupyter, `import qinetic` and display a model to see its
summary; the library leaves the matplotlib backend alone (inline figures).

## Tests

```bash
pip install -e ".[test]"
pytest -m "not slow"       # fast set (minutes): the paper's tables, gradient vs force, MnPS3 in W/m, heater, ...
pytest                    # everything, including the slow paper-level grids
```

`tests/regression/golden.json` holds reference numbers of eight small models (bands, linear, second-order and light
responses); `tests/test_regression.py` fails on any numerical change. If a change is intended, regenerate them with
`python tests/regression/golden.py` and say why in the commit message.

## Examples

| file | what it shows |
|---|---|
| `afm_honeycomb.toml` | PT-symmetric Néel antiferromagnet: no thermal Hall, spin Nernst, second-order heat response |
| `afm_ribbon_light.toml` | the same in a ribbon (gradient vs Luttinger force) and a flake, and its photocurrents |
| `fm_honeycomb.toml` | honeycomb ferromagnet: magnon thermal Hall effect from the Berry curvature |
| `mnps3.toml` | monolayer MnPS3 with exchange constants from neutron scattering (meV), currents in W/m |
| `square_afm.toml` | a different lattice (square Néel antiferromagnet, `type = "square_neel"`) |
| `kagome_fm.toml` | kagome ferromagnet with DMI: topological magnon bands (Chern -1, 0, +1), flat band without DMI |
| `kagome_breathing_fm.toml` | breathing kagome (no inversion): a purely intrinsic, Drude-free second-order heat current |
| `kagome_afm_jarosite.toml` | non-collinear: kagome 120-degree order with jarosite DMI, umbrella canting, thermal Hall |
| `kagome_afm_breathing.toml` | non-collinear with broken inversion: nonreciprocal magnons and a second-order heat current at finite tau |
| `lieb_ferrimagnet.toml` | Lieb ferrimagnet: one magnon branch of each spin plus an exactly flat band |
| `kitaev_honeycomb.toml` | Kitaev magnet in a [111] field (cubic frame): topological magnons and thermal Hall effect |
| `afm_honeycomb_strain.toml` | the paper's antiferromagnet under 1% uniaxial strain: lowered symmetry, strain dipole of the trefoil |
| `afm_bilayer_sliding.toml` | AB bilayer of the Néel antiferromagnet: zero-field thermal Hall of antiparallel layers, sliding |
| `phonons_hbn.toml` | phonons of an hBN-like monolayer: no Drude second-order heat (time reversal); strain opens the phonon Berry dipole |
| `bosons_quadratic.toml` | a quadratic boson model given directly (no spins): complex hoppings and pairing |
| `afm_honeycomb_field.toml` | the same antiferromagnet above the spin-flop: canted order (global relaxation), a disk relaxed site by site |
| `afm_honeycomb_heater.toml` | laser heater: bulk harmonics of the trefoil and the self-consistent lattice temperature of both domains |
| `afm_armchair_ribbon.toml` | the paper's antiferromagnet in a rectangular cell: ribbons with armchair edges and a plateau profile |
| `reproductions/` | other works on the same bands (see below) |

## Verification against published results

`benchmarks/` reproduces published magnon responses, one folder per paper. Each folder holds:

- the model input;
- an independent implementation of the paper's closed formulas (`reference.py`);
- the converged calculation, run on a cluster (`run.py`), with provenance: code version, commit, machine and inputs in `meta.json`;
- acceptance checks (`compare.py`, which writes `report.json`);
- a `README.md` with a "paper | here" table of conventions.

The parameters are fixed from the paper's equations, never fitted. `benchmarks/REPORT.md` summarizes the
agreement and the differences found, `registry.toml` lists the cases and `references.bib` the references.

| response | cases |
|---|---|
| spin Nernst (linear) | Zyuzin & Kovalev 2016; Cheng, Okamoto & Xiao 2016 |
| thermal Hall (linear) | Owerre 2016; Mook, Henk & Mertig 2014; Chern, Zhang & Kim 2021 (Kitaev); Ghader 2021 (bilayers); Neumann, Mook, Henk & Mertig 2021 (field sweep, MnPS3) |
| second order | Kuwabara & Nasu 2026 (tau^0 heat); Kondo & Akagi 2022 (tau^1 spin, strain) |
| light | Ishizuka & Sato 2019; Fujiwara, Kitamura & Morimoto 2023; Wang, Zhu & Su 2023 |
| virtual experiments | Hirata et al. 2025 (2-omega lock-in); Zhang & Cheng 2021 (edge accumulation); Cornelissen et al. 2016 (nonlocal, LSSE); Anderson 1952, Mourigal et al. 2013 (neutrons); Chatterjee et al. 2019, Du et al. 2017 (NV); Vaidya et al. 2020 (Pt detector) |

The quick checks of every case run in the test suite (`tests/test_benchmarks.py`). **All result figures are in
[`docs/gallery.md`](docs/gallery.md).**

## Virtual experiments

`qinetic.experiments` turns the response coefficients into laboratory signals for a given geometry. The inputs that
the engine cannot provide are documented parameters with literature values: interface conductances, the spin
Hall angle of the metal, relaxation lengths and the phonon conductivity.

| module | set-up | signal |
|---|---|---|
| `geometries.heater` | laser heater (spot) | temperature and heat-current maps, the trefoil |
| `lockin_2omega` | Hall bar with AC heaters, lock-in | Delta T_perp at omega and 2 omega vs current, bar angle (C3 trefoil), T |
| `edge_accumulation` | spin Nernst bar, open edges or Pt contacts | S^z(y) profile, ISHE voltage |
| `nonlocal_pt` | Pt injector and detector | nonlocal voltage vs distance (1 omega electrical, 2 omega thermal) |
| `spin_seebeck` | magnet/Pt bilayer (LSSE) | ISHE voltage vs thickness, T, B |
| `neutron` | inelastic neutron scattering | S(q, omega) along paths and constant-energy cuts (collinear and non-collinear; `[model] bdg = true` for collinear inputs) |
| `nv_relaxometry` | NV centre above the magnet | 1/T1 vs height, frequency, T, B |
| `photocurrent_detection` | light-driven currents into Pt | ISHE voltage, absorbance, THz emission |

From the input file: `[[experiment]]` tables, with the physical units in `[units]` (`energy_meV`, `length_A`,
`layer_spacing_A`). `qkt run` writes `experiment_<n>_<type>.json` and a figure for each table. The types are
`neutron`, `nv`, `edge`, `lockin`, `nonlocal`, `spin_seebeck` and `photodetector`; their parameters are listed in
`experiments/runners.py`. Example: `examples/mnps3_experiments.toml`, with neutrons, edge accumulation and the 2-omega
lock-in for MnPS3:

```toml
[[experiment]]
type = "lockin"                 # Hall bar with an AC heater, lock-in at 2 omega
T = 30.0                        # K
angles = { start = 0.0, stop = 120.0, num = 9 }   # bar vs crystal: the C3 trefoil, sin 3 theta
```

Python examples are in `examples/experiments/`. Two points about the physics:

- The Aharonov-Casher vertex, the default light coupling, is of order v/c of a Zeeman vertex. A measurable
  electrically driven magnon photocurrent needs a magnetoelectric vertex (exchange striction, passed through
  `model.light`).
- The spin signals need a conserved S^z.

## Reproducing other works

`examples/reproductions/` evaluates formulas of other works on the same magnon bands (`qinetic.literature`):

* `kuwabara_nasu_fig5.py` reproduces Fig. 5 of A. Kuwabara and J. Nasu, Phys. Rev. B 114, 105107 (2026): their
  intrinsic nonlinear thermal Hall conductivity, Eqs. (89)-(91), with its decomposition, and the curve of the
  quantum kinetic theory of Varshney *et al.*, Phys. Rev. B 108, 165412 (2023), which they draw for comparison. The
  latter is this package's force drive with Varshney's source ordering, adiabatic relaxation and the state only
  (`literature.varshney_intrinsic`). Both agree with their figure (one common sign: their figure is drawn with the
  y axis opposite to the lattice of their Eq. (86)), and the script adds this package's own result for the model.
  `tests/test_literature.py` checks it.

## Data of the article

`paper/figure_data/` holds the data of every figure of the article and its Supplemental Material, one CSV file
per panel; `paper/README.md` describes them.

## How to cite

If you use this code, please cite G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Zero-field nonlinear magnon thermal Hall
effect in PT-symmetric antiferromagnets* (2026).

## License

MIT (see `LICENSE`).
