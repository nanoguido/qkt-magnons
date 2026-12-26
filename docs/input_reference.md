# Input file reference

Generated from `src/qinetic/inputs/schema.py` (`qkt schema`); do not edit by hand.

Plain numbers are in code units: energies in the unit of the input, `k_B = hbar = 1`. Quantities may also be written with a unit, e.g. `J = "2.5 meV"`, `temperatures = ["10 K", "20 K"]`, `tau = ["10 ps"]`, `Bz = "2 T"`; this needs `[units] energy_meV` (and `g` for fields, default 2). Unknown keys are reported with a suggestion.

## `[model]`

What the system is.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `name` | str | `"model"` |  | label used in logs and figures |
| `hamiltonian` | str | `"spins"` |  | spins (spin waves), phonons (masses and springs) or a quadratic model (bosons or fermions). One of `spins`, `phonons`, `quadratic`. |
| `statistics` | str | `"bose"` |  | quantum statistics (fermi: hamiltonian = "quadratic"; with [[pairing]]: superconductor, BdG). One of `bose`, `fermi`. |
| `mu` | number | `0.0` | energy (`"meV"`, `"K"`, `"THz"`) | chemical potential (fermions) |
| `S` | number | `1.0` |  | spin length |
| `quantum_anisotropy` | bool | `true` |  | K (S^z)^2 -> -K (2S-1) n (true) or the classical -2 K S n (false) |
| `bdg` | bool | `false` |  | force the BdG (non-collinear) builder |
| `spin_axis` | vector | `[0, 0, 1]` |  | spin component carried by the spin current |

## `[lattice]`

Bravais lattice, basis and magnetic order.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `type` | str |  |  | a preset lattice instead of a1, a2, sites. One of `square`, `square_neel`, `triangular`, `honeycomb`, `kagome`, `lieb`. |
| `a` | number | `1.0` |  | nearest-neighbour distance of a preset |
| `a1` | vector |  |  | first primitive vector (along x for ribbons and flakes) |
| `a2` | vector |  |  | second primitive vector |
| `sites` | list |  |  | basis positions |
| `names` | list |  |  | site labels |
| `spins` | list |  |  | collinear order: +1 (up) or -1 (down) per site |
| `directions` | list |  |  | non-collinear order: a 3-vector per site |
| `angles` | list |  |  | non-collinear order: [theta, phi] in degrees per site |
| `relax` | any | `false` |  | true: relax to the nearest stationary point; "global": lowest of several minimizations |

## `[[interaction]]`

One table per coupling; bonds by neighbour shell or listed.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `type` | str |  |  | kind of coupling. One of `heisenberg`, `dmi`, `exchange`. |
| `shell` | int |  |  | n-th neighbour shell (found from the lattice) |
| `bonds` | list |  |  | explicit bonds [i, j, n1, n2, ...] |
| `direction` | vector |  |  | keep only bonds parallel to this direction |
| `sites` | list |  |  | keep only bonds between these sites |
| `J` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | exchange, J S_i.S_j (J > 0 antiferromagnetic) |
| `Jz` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | XXZ: diag(J, J, Jz) |
| `D` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | out-of-plane DMI, D nu_ij z.(S_i x S_j) |
| `Dp` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | in-plane DMI (jarosite type) |
| `frame` | str | `"crystal"` |  | frame of the exchange tensor. One of `crystal`, `kitaev`. |
| `K` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | Kitaev coupling (frame = "kitaev") |
| `Gamma` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | Gamma coupling |
| `Gamma_p` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | Gamma' coupling |
| `theta_z` | number |  |  | rotation of the Kitaev frame about z (degrees) |
| `Jxx` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component xx of the exchange tensor |
| `Jxy` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component xy of the exchange tensor |
| `Jxz` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component xz of the exchange tensor |
| `Jyx` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component yx of the exchange tensor |
| `Jyy` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component yy of the exchange tensor |
| `Jyz` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component yz of the exchange tensor |
| `Jzx` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component zx of the exchange tensor |
| `Jzy` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component zy of the exchange tensor |
| `Jzz` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | component zz of the exchange tensor |
| `layers` | list |  |  | interlayer coupling between these two layers, e.g. [0, 1] |
| `cutoff` | number |  |  | interlayer: 3D distance up to which pairs are coupled |
| `decay_length` | number |  |  | interlayer: J(d) = J exp[-(d - d0)/decay_length] |
| `strain_exponent` | number |  |  | strain: coupling ~ (d0/d)^strain_exponent |
| `strain_decay` | number |  |  | strain: coupling ~ exp[-(d - d0)/strain_decay] |

## `[anisotropy]`

Single-ion anisotropy K (S.u)^2 (also several [[anisotropy]] tables).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `K` | numlist |  | energy (`"meV"`, `"K"`, `"THz"`) | K < 0 easy axis; a number or one per site |
| `axis` | vector | `[0, 0, 1]` |  | the axis u |

## `[field]`

Magnetic field (Zeeman energy).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `Bz` | numlist |  | field (`"T"`) or energy | -Bz S^z: energy, or a field such as "2 T" (with [units] g) |
| `B` | list |  | field (`"T"`) or energy | 3-vector field (or one per site) |

## `[strain]`

Uniform strain; couplings follow the bond lengths.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `tensor` | list |  |  | 2x2 strain tensor |
| `uniaxial` | number |  |  | uniaxial strain along angle |
| `angle` | number |  |  | direction of the uniaxial strain (degrees) |
| `poisson` | number |  |  | Poisson ratio of the uniaxial strain |
| `biaxial` | number |  |  | isotropic strain |
| `shear` | number |  |  | shear strain |

## `[layers]`

Commensurate multilayer of the monolayer.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `number` | int |  |  | number of layers |
| `stacking` | str |  |  | e.g. "AA", "AB" |
| `shifts` | list |  |  | in-plane shift of every layer (instead of stacking) |
| `interlayer_distance` | number | `1.0` |  | layer spacing (lattice length units) |
| `sliding` | vector |  |  | extra shift of the top layer |
| `spins` | list |  |  | order of every layer (collinear) |
| `directions` | list |  |  | order of every layer (non-collinear) |

## `[[onsite]]`

Quadratic model: on-site energy.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `site` | int |  |  |  |
| `eps` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | on-site energy |

## `[[hopping]]`

Quadratic model: hoppings [i, j, n1, n2, re, im].

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `bonds` | list |  |  |  |
| `t` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | interlayer hopping |
| `layers` | list |  |  | interlayer coupling between these two layers, e.g. [0, 1] |
| `cutoff` | number |  |  | interlayer: 3D distance up to which pairs are coupled |
| `decay_length` | number |  |  | interlayer: J(d) = J exp[-(d - d0)/decay_length] |
| `strain_exponent` | number |  |  | strain: coupling ~ (d0/d)^strain_exponent |
| `strain_decay` | number |  |  | strain: coupling ~ exp[-(d - d0)/strain_decay] |

## `[[pairing]]`

Quadratic model: pairings [i, j, n1, n2, re, im].

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `bonds` | list |  |  |  |
| `Delta` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | interlayer pairing |
| `layers` | list |  |  | interlayer coupling between these two layers, e.g. [0, 1] |
| `cutoff` | number |  |  | interlayer: 3D distance up to which pairs are coupled |
| `decay_length` | number |  |  | interlayer: J(d) = J exp[-(d - d0)/decay_length] |
| `strain_exponent` | number |  |  | strain: coupling ~ (d0/d)^strain_exponent |
| `strain_decay` | number |  |  | strain: coupling ~ exp[-(d - d0)/strain_decay] |

## `[charges]`

Quadratic model: tracked densities, name = one value per site.

Any key name: one value per site.

## `[phonons]`

Phonons: masses and displacement directions.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `masses` | list |  |  | one mass per site |
| `directions` | str | `"xyz"` |  | displacement components kept |
| `w0` | number | `1.0` |  | frequency unit of the (b, b^dag) basis |
| `raman` | any |  | energy (`"meV"`, `"K"`, `"THz"`) | Raman spin-phonon coupling h (one value or one per site): breaks time reversal, phonon Chern bands and Hall effect |

## `[[force]]`

Phonons: springs on a shell or listed bonds.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `shell` | int |  |  |  |
| `bonds` | list |  |  |  |
| `direction` | vector |  |  |  |
| `sites` | list |  |  |  |
| `longitudinal` | number |  |  | spring along the bond |
| `transverse` | number |  |  | in-plane spring across the bond |
| `out_of_plane` | number |  |  | spring along z |
| `gruneisen` | number |  |  | strain: spring ~ (d0/d)^gruneisen |
| `layers` | list |  |  | interlayer coupling between these two layers, e.g. [0, 1] |
| `cutoff` | number |  |  | interlayer: 3D distance up to which pairs are coupled |
| `decay_length` | number |  |  | interlayer: J(d) = J exp[-(d - d0)/decay_length] |
| `strain_exponent` | number |  |  | strain: coupling ~ (d0/d)^strain_exponent |
| `strain_decay` | number |  |  | strain: coupling ~ exp[-(d - d0)/strain_decay] |

## `[[magnetoelastic]]`

Magnon-phonon coupling dS_i^T Lambda u_j.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `bonds` | list |  |  | [i, j, n1, n2, 9 entries of Lambda] |

## `[units]`

Physical units (needed for quantities written with units and for SI outputs).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `energy_meV` | number |  |  | the energy unit of the input, in meV |
| `length_A` | number |  |  | the length unit of the lattice, in Angstrom |
| `layer_spacing_A` | number | `6.5` |  | interlayer spacing for 3D densities, Angstrom |
| `g` | number | `2.0` |  | g factor for fields written in tesla |
| `temperature` | str | `"code"` |  | "K": plain temperatures of [calculation] are in kelvin. One of `code`, `K`. |
| `tau_ps` | any | `[10.0]` |  | relaxation times of physical.csv, ps |
| `gradT_K_per_um` | number | `1.0` |  | temperature gradient of physical.csv, K/um |
| `phonon_sheet_conductance` | number |  |  | W/K, for the transverse temperature difference |

## `[calculation]`

Common settings.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `temperatures` | span | `1.0` | temperature (`"K"`) | a number, a list or {start, stop, num} |

## `[bulk]`

Infinite crystal: linear and second-order responses.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `N` | any | `150` |  | k grid N x N, or [N1, N2] |
| `observables` | list |  |  | "heat", "spin" or any charge of [charges] (default: heat and every charge of the model) |
| `drives` | list | `["gradient"]` |  | "gradient" (temperature), "force", "zeeman" (field gradient), "electric" (E field; needs [charges] charge) |
| `orders` | list | `[1, 2]` |  | orders in the gradient |
| `transport` | bool | `true` |  | remove magnetization currents (transport coefficients) |
| `tau1_magnetization` | bool |  |  | remove the curl of the tau-linear magnetization (default: transport) |
| `tau` | list | `[]` | time (`"ps"`) | also sum_n tau^n kappa^(n) at these relaxation times |
| `force_relaxation` | str | `"same"` |  | force drive: every order relaxes at 1/tau (same) or n/tau (adiabatic). One of `same`, `adiabatic`. |
| `ordering` | str | `"luttinger"` |  | force drive source term. One of `luttinger`, `varshney`. |
| `decompose` | bool | `false` |  | split kappa^(0) by origin |
| `exact_tau` | list |  | time (`"ps"`) | second order without the tau expansion |
| `component` | str | `"x;yy"` |  | component of decompose |
| `orbital` | bool | `false` |  | orbital angular momentum currents |
| `heater_harmonics` | bool | `false` |  | harmonics of the heat deposited around a spot |

## `[ribbon]`

Strip with edges, a temperature profile across it.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `Ny` | int | `80` |  | cells across |
| `Nkx` | int | `160` |  |  |
| `tau` | list | `[5.0]` | time (`"ps"`) |  |
| `observables` | list | `["heat"]` |  |  |
| `drives` | list | `["gradient"]` |  |  |
| `force_relaxation` | str | `"same"` |  | One of `same`, `adiabatic`. |
| `direction` | str | `"along"` |  | One of `along`, `across`. |
| `profile` | str | `"linear"` |  | One of `linear`, `plateau`. |
| `fade` | number | `0.25` |  |  |
| `magnetization_centre` | any |  |  |  |

## `[polarization]`

Polarization of the lowest bands of every sector of a conserved charge (e.g. spin).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `charge` | str |  |  | a charge of [charges] that commutes with H, e.g. "sz" |
| `bands_per_sector` | int | `1` |  | lowest bands of every sector |
| `N` | any | `60` |  | k grid |

## `[floquet]`

Periodic drive (light) by Peierls substitution; every calculation uses the high-frequency effective model H_0 + sum [H_m, H_-m]/(m omega).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `omega` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | drive frequency (photon energy) |
| `A0` | number |  |  | amplitude of the Peierls phase per unit length (electrons: e A0 / hbar; magnons: Aharonov-Casher, g mu_B E0 / (hbar c^2)) |
| `polarization` | str | `"left"` |  | One of `left`, `right`, `linear`. |
| `angle` | number | `0.0` |  | linear polarization: angle of A to x (degrees) |
| `harmonics` | int | `3` |  | harmonics m = 1 .. harmonics kept in H_eff |

## `[meanfield]`

Self-consistent Hubbard mean field on the quadratic fermion model (models/meanfield.py); the converged model replaces [model] for every calculation table.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `U` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | on-site Hubbard U (< 0: s-wave pairing, > 0: magnetism) |
| `order` | str | `"para"` |  | seed of the order. One of `para`, `bcs`, `ferro`, `neel`. |
| `T` | number | `0.0` | temperature (`"K"`) | temperature of the self-consistency |
| `N` | int | `64` |  | k grid N x N |
| `filling` | number |  |  | electrons per cell (default: keep [model] mu) |
| `mixing` | number | `0.5` |  | linear mixing x <- (1-a) x + a x_out |
| `tol` | number | `1e-10` |  |  |
| `max_iter` | int | `2000` |  |  |
| `hartree` | bool | `true` |  | false: reduced BCS (Hartree shift absorbed into mu) |
| `spins` | list |  |  | [[up, down], ...] orbitals of the Hubbard sites (default [0,1], [2,3], ...) |
| `pattern` | list |  |  | neel: sign of every Hubbard site (default +1, -1, ...) |
| `seed` | number | `0.3` |  | size of the initial symmetry breaking |

## `[hallbar]`

Six-terminal Hall bar (multi-terminal Landauer-Buttiker, Hermitian models).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `Nx` | int | `30` |  | device length (cells along a1) |
| `Ny` | int | `12` |  | device width (cells along a2) |
| `width` | int | `4` |  | side leads: window width (cells along a1) |
| `energies` | list | `[0.0, 0.0, 1]` |  | [E_min, E_max, points] (fermions: from mu) |
| `disorder` | number | `0.0` |  | Anderson disorder W in the device |
| `samples` | int | `1` |  | disorder samples averaged |
| `seed` | int | `0` |  |  |
| `eta` | number | `1e-08` |  | imaginary part of the energy |

## `[transport]`

Two-terminal Landauer-Buttiker transport along a1 (Hermitian models).

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `Ny` | int | `20` |  | cells across the ribbon (along a2) |
| `Nx` | int | `1` |  | device length in principal layers |
| `energies` | list | `[-1.0, 1.0, 201]` |  | [E_min, E_max, points] (fermions: from mu) |
| `disorder` | number | `0.0` |  | Anderson disorder W: on-site energies in [-W/2, W/2] |
| `samples` | int | `1` |  | disorder samples averaged |
| `seed` | int | `0` |  |  |
| `charge` | str |  |  | resolve T by a diagonal charge arriving in the right lead, e.g. "sz" |
| `eta` | number | `1e-08` |  | imaginary part of the energy |
| `andreev` | bool | `false` |  | superconductors: normal metal - superconductor junction, conductance G(eV) in e^2/h |
| `barrier` | number | `0.0` |  | andreev: tunnel barrier on the last normal layer |
| `lead_mu` | number |  |  | andreev: chemical potential of the normal lead (default: the model's) |

## `[josephson]`

Josephson junction S | N | S cut along a1 from a superconductor (geometries/josephson.py): Andreev levels E_n(phi) and current I(phi) at every temperature of [calculation].

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `n_left` | int | `40` |  | cells of the left superconductor along a1 (>> coherence length) |
| `n_right` | int |  |  | cells of the right superconductor (default: n_left) |
| `n_normal` | int | `0` |  | cells of the normal region (no pairing); 0: direct S-S contact |
| `barrier` | number | `0.0` | energy (`"meV"`, `"K"`, `"THz"`) | on-site potential U of the normal region (n_normal = 0: of the last left cell) |
| `Ny` | int | `1` |  | cells across (along a2); 1 for a wire |
| `phases` | list | `[0.0, 2.0, 81]` |  | [phi_min, phi_max, points], phi in units of pi |
| `levels` | int | `4` |  | lowest non-negative BdG levels reported at every phi |
| `follow` | bool | `false` |  | follow one Andreev level adiabatically (fixed fermion parity; 4 pi periodic if topological); needs a small phase step |

## `[finite]`

Spectrum of a finite system (Hermitian models): edge and corner states.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `geometry` | str | `"flake"` |  | One of `flake`, `ribbon`. |
| `Nx` | int | `10` |  | flake: cells along a1 |
| `Ny` | int | `10` |  | cells along a2 |
| `Nkx` | int | `200` |  | ribbon: k points along a1 |
| `charge` | str |  |  | a diagonal charge of [charges] resolved per state, e.g. "sz" |
| `corner_radius` | number |  |  | flake: corner region radius (default: the largest lattice vector) |
| `edge_width` | number |  |  | edge region width (default: half the largest lattice vector) |
| `corner_threshold` | number | `0.5` |  | corner state: weight near one corner above this |

## `[pump]`

Thouless pump: parameters varied over one adiabatic cycle, pumped charge.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `vary` | list |  |  | [{path = "onsite.0.eps", offset, cos, sin}]: x(phi) = offset + cos cos phi + sin sin phi; path: dotted keys and list indices of the input |
| `steps` | int | `48` |  | phases per cycle |
| `N` | any | `[60, 1]` |  | k grid [N1, N2] |
| `direction` | int | `0` |  | 0: along a1, 1: along a2 |
| `bands` | list |  |  | band group (default: the filled bands, fermions) |
| `shift` | number | `0.0` |  | k-grid offset |

## `[torus]`

Ribbon closed along y with a sinusoidal temperature.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `Ny` | int | `120` |  |  |
| `Nkx` | int | `80` |  |  |
| `tau` | list | `[0.0, 1.0]` | time (`"ps"`) |  |
| `observables` | list | `["heat"]` |  |  |

## `[flake]`

Finite flake with the temperature on every site.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `Nx` | int |  |  |  |
| `Ny` | int | `20` |  |  |
| `tau` | number | `5.0` | time (`"ps"`) |  |
| `gradient_axis` | str | `"y"` |  | One of `x`, `y`. |
| `alpha` | number | `0.0` |  |  |
| `relax_order` | bool | `false` |  | relax the classical order site by site (free edges) |
| `radius` | number |  |  | cut a disk of this radius |

## `[heater]`

Disk heated by a laser spot, solved self-consistently.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `radius` | number | `20.0` |  |  |
| `sigma` | number |  |  |  |
| `tau` | number | `1.0` | time (`"ps"`) |  |
| `alpha` | number | `0.0` |  |  |
| `local_eq` | str | `"weyl"` |  | One of `weyl`, `kubo-mori`. |
| `phonon_ratio` | number | `1.0` |  |  |
| `tau_mm` | number |  | time (`"ps"`) |  |
| `relax_order` | bool | `false` |  | relax the classical order site by site (free edges) |
| `Nx` | int |  |  |  |
| `Ny` | int |  |  |  |

## `[light]`

DC photocurrents and absorption.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `omega` | span |  | energy (`"meV"`, `"K"`, `"THz"`) | photon energy: number, list or {start, stop, num}; e.g. "1.2 THz" |
| `polarization` | list | `["x"]` |  | "x", "y", "sigma+", "sigma-" |
| `gamma` | number | `0.05` | energy (`"meV"`, `"K"`, `"THz"`) | damping |
| `gamma2` | number |  | energy (`"meV"`, `"K"`, `"THz"`) | damping of the second-order density matrix (default gamma) |
| `coupling` | str | `"ac"` |  | One of `ac`, `zeeman_z`, `striction`. |
| `g` | list |  |  | zeeman_z: g factor per site |
| `striction` | list |  |  |  |
| `observables` | list | `["spin"]` |  |  |
| `N` | any | `120` |  |  |

## `[[experiment]]`

Virtual experiments: type and its parameters (lab units in the key names).

## `[output]`

Where results go.

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `folder` | str |  |  | output folder (default results/<input name>) |
| `plots` | bool | `true` |  | write figures |

## Virtual experiments (`[[experiment]]` by `type`)

Common keys: `type`, `N` (k grid). The plain numbers are in the unit named in the key (`tau_ps` in ps, `width_um` in micrometres, `T` in kelvin); any of them may be written with a unit instead (`width_um = "0.03 mm"`). `tau = "200 fs"` is accepted by every type that has a relaxation time.

### `neutron`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `path` | list |  |  |  |
| `labels` | list |  |  |  |
| `omega` | span |  |  | energy units |
| `T` | any | `0.0` | temperature | K |
| `fwhm` | number | `0.05` |  |  |
| `ion` | str |  |  |  |
| `n` | int | `120` |  |  |

### `nv`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `heights_nm` | any |  | length |  |
| `frequencies_GHz` | any |  | frequency |  |
| `B_T` | any |  | field |  |
| `T` | any | `10.0` | temperature | K |
| `linewidth` | number | `0.01` |  |  |
| `nq` | int | `300` |  |  |
| `ntheta` | int | `12` |  |  |

### `edge`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `T` | any |  | temperature | K |
| `tau_ps` | any | `10.0` | time |  |
| `width_um` | any | `20.0` | length |  |
| `lambda_um` | any | `1.0` | length |  |
| `gradT_K_per_mm` | number | `1.0` |  |  |
| `length_mm` | any |  | length |  |
| `pt` | any |  |  |  |

### `lockin`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `T` | any | `30.0` | temperature | K |
| `tau_ps` | any | `10.0` | time |  |
| `angles` | span |  |  |  |
| `current_uA` | any | `20.0` | current |  |
| `frequency_Hz` | any | `13.0` | frequency |  |
| `heat_capacity` | number | `150000.0` |  |  |
| `heater_ohm` | number | `100.0` |  |  |
| `kappa_phonon` | number | `1.0` |  |  |
| `length_um` | any | `200.0` | length |  |
| `width_um` | any | `40.0` | length |  |
| `thickness_nm` | any | `50.0` | length |  |
| `nx` | int |  |  |  |
| `ny` | int |  |  |  |

### `nonlocal`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `T` | any | `150.0` | temperature | K |
| `tau_s` | any | `1e-13` | time |  |
| `alpha_G` | number | `0.001` |  |  |
| `distances_um` | any |  | length |  |
| `film_nm` | any | `200.0` | length |  |
| `kappa` | number | `7.0` |  |  |
| `lambda_m_um` | any | `2.0` | length |  |
| `pt` | any |  |  |  |

### `spin_seebeck`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `T` | any |  | temperature | K |
| `tau_s` | any | `1e-13` | time |  |
| `film_um` | any | `1.0` | length |  |
| `lambda_m_um` | any | `2.0` | length |  |
| `pt` | any |  |  |  |

### `photodetector`

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `omega` | span |  |  |  |
| `T` | any | `10.0` | temperature | K |
| `E0_V_per_m` | number | `1000000.0` |  |  |
| `coupling` | str | `"ac"` |  |  |
| `dipole` | number |  |  |  |
| `gamma` | number | `0.05` |  |  |
| `pol_angle` | number | `0.0` |  |  |
| `pt_length_mm` | any | `1.0` | length |  |

### `pt` (metal contact, inside an experiment table)

| key | type | default | unit | meaning |
|---|---|---|---|---|
| `theta_SH` | number |  |  |  |
| `thickness_nm` | any |  | length |  |
| `width_nm` | any |  | length |  |
| `sigma_c` | number |  |  |  |
| `lambda_e_nm` | any |  | length |  |
| `G_s_over_chi` | number |  |  |  |
| `g_s` | number |  |  |  |
| `length_mm` | any |  | length |  |

