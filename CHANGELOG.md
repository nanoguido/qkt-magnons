# Changelog

## Unreleased (0.6.0)

* **Fermions.** `[model] statistics = "fermi"` (quadratic models without pairing) and `mu`; drive `"electric"`
  (uniform field, j = sigma E) for any model with a charge named `charge`; Fermi occupations, their analytic
  derivatives and the magnetization corrections (thermal Hall) for fermions. Checked against TKNN (sigma_xy = e^2/h
  in the Haldane model), the Wiedemann-Franz law (Lorenz ratio pi^2/3) and the Sodemann-Fu Berry-curvature-dipole
  formula (tutorials 18 and 19).
* Physics core: one BdG assembler (`models/bdg.py`); engines read the model contract only (no input-layer imports);
  `Statistics` objects (Bose, Fermi) with analytic derivatives instead of finite differences; any charge of the model
  is an observable (`"number"`, `"charge"`, ...); explicit grid cache. A Hamiltonian override (`model["H"] = f`) now
  drives the velocities too (they came from the stale Bloch table).
* Collisions between species (`engines.interspecies`, `models.vertices`): Fermi golden rule on k grids with on-shell
  statistical factors and fixed or adaptive (Yates et al. 2007) Gaussian broadening; mode-resolved rates of both
  species; the linearized two-species collision operator (symmetric, positive semidefinite, conserving number, spin and
  crystal momentum); coupled Boltzmann response with drag (Onsager matrix, weak-coupling closed form). Vertices: s-d
  exchange (electron-magnon) and exchange striction (magnon-phonon); tutorial 33.
* Viscosity of 2D quasiparticle fluids (`engines.viscosity`): tau-basis algebra; allowed components from the magnetic
  Neumann principle and Onsager-Casimir relations (magnetic or spin point groups); relaxation-time and intrinsic
  (interband Kubo = Berry-curvature) tensors of any number-conserving band structure; Galerkin solution of the
  linearized Uehling-Uhlenbeck equation of magnons with the universal amplitude M = 2g[1 + zeta x1.x2];
  skew-scattering Hall viscosity; tutorial 36.
* Magnon Bose-Einstein condensation and Josephson effects (`analysis.bec`): magnon gas at chemical potential mu
  (density, energy, finite-grid critical density, condensate fraction, T_c), optional periodic stacking (3D); band
  minima and mass tensors (degenerate minima as in YIG); parabolic closed forms and the exact LSWT Bessel series of the
  square-lattice ferromagnet; two-mode Gross-Pitaevskii model (Smerzi et al. 1997: plasma frequency, self-trapping,
  dc and ac Josephson effects) with parameters from a weak link cut from the lattice model, and the full lattice GP
  equation; tutorial 34.
* `[josephson]` table for `qkt run`: S | N | S junctions cut from a superconducting model; Andreev levels E_n(phi) with
  their junction weight, the current I(phi) per temperature, the critical current, the normal-state transmission and
  optionally a level followed at fixed fermion parity (4 pi periodicity); josephson.json, .csv and .png.
* Tutorial 35: chiral phonons of hBN (Zhang-Niu 2015, Fig. 1: sublattice circular polarization and pseudo angular
  momentum at K/K', rotation-centre dependence; valley contrast, J = 0 in equilibrium, J odd in a Raman term).
* Josephson junctions (`geometries.josephson`): S | N | S or S-I-S junctions cut from any superconducting quadratic
  model with a phase phi on the right pairing: BdG spectrum vs phi, Andreev levels, the current I = (2e/hbar) dF/dphi
  at temperature T, levels followed at fixed fermion parity (4 pi-periodic topological junctions), normal-state
  transmission of the same junction; checked against Kulik-Omelyanchuk, Beenakker, Ambegaokar-Baratoff and
  Kwon-Sengupta-Yakovenko.  Tutorial 30: Rashba nanowire (Lutchyn-Sau-Das Sarma, Oreg-Refael-von Oppen): transition
  at V_z = sqrt(Delta^2 + mu^2), Majorana end modes, 2 e^2/h zero-bias peak, s-wave and topological junctions.
* Self-consistent Hubbard mean field (`models.meanfield`, `[meanfield]` table): Hartree plus on-site s-wave pairing
  on top of any quadratic fermion model, at temperature T with fixed mu or fixed filling, linear mixing; returns the
  converged model (normal or BdG; every engine runs on it), the order parameters (Delta, m), the grand potential,
  iterations and error; critical temperature and coupling from the linearized self-consistency; tutorial 31 (BCS
  2 Delta / T_c = 3.524 -> 3.528 and Delta(T), Stoner criterion, Neel moment, gap and T_N against the exact
  square-lattice density of states).
* Multi-terminal Landauer-Buttiker transport (`geometries.multiterminal`, `[hallbar]` table): a finite Nx x Ny device
  cut from the Bloch table with any number of semi-infinite leads of the same material on its four edges (side leads
  are ribbons along a2, any lattice), full transmission matrix T_pq(E) with Fisher-Lee reflections and sum rules,
  Buttiker formula and four-terminal resistances, Anderson disorder, time-reversed partner, thermal conductance
  matrices; tutorial 32 (six-terminal Hall bars: R_xy = -h/(C e^2) and R_xx = 0 of Chern insulators, also under
  disorder; Hofstadter TKNN plateaus; Onsager-Buttiker reciprocity).
* Fixed: lattice (Fukui-Hatsugai-Suzuki) Chern numbers no longer add intracell-position phases at the zone boundary;
  they were wrong for cells with general positions (e.g. 0 for every Hofstadter band; honeycomb was unaffected).
* Floquet driving (`models.floquet`, `[floquet]` table): light by Peierls substitution (Aharonov-Casher for
  magnons), harmonics, exact quasienergies in Sambe space, and the high-frequency effective model as an ordinary
  Bloch table, so every engine and geometry runs on it; tutorial 29 (photo-induced magnon Chern bands and thermal
  Hall; Oka-Aoki gap and quantized Hall of graphene).
* Superconductors: fermionic Bogoliubov-de Gennes models (`[[pairing]]` with `statistics = "fermi"`), Kitaev's
  Majorana number (`analysis.majorana_number`, Pfaffian), Majorana end modes of finite wires
  (`geometries.finite.majorana_modes`), normal metal - superconductor conductance (`[transport] andreev = true`);
  tutorial 28 (Kitaev chain; s-wave BTK limits; half-quantized thermal Hall of the chiral p-wave superconductor).
* Two-terminal Landauer-Buttiker transport (`geometries.transport`, `[transport]` table): lead surface Green
  functions by decimation, recursive Green functions, Anderson disorder averaged over samples, transmission resolved
  by a conserved charge; G, Seebeck, kappa, Lorenz number (fermions) and kappa (bosons) at every temperature;
  tutorial 27 (chiral edge channels of the Haldane model under disorder).
* Spectra of finite systems (`geometries.finite`: `flake_spectrum`, `ribbon_spectrum`; `[finite]` table): corner,
  edge and bulk weight and a resolved charge for every state, for any Hermitian model; tutorial 26 (spin-polarized
  corner states of the 2D AFM Rice-Mele model).
* Magnon valley Hall and orbital Hall coefficients (`analysis.valley_hall`, `valley_labels`); tutorial 25
  (ferroelectric switching in Ti2F3, Du et al., APL 128, 152901 (2026)): gap at K, valley Hall checked against the
  paper's Eq. (2) with an independent Kubo curvature, switching of the valley and nonlinear Hall effects.
* Polarization resolved by a conserved charge (`analysis.polarization_by_charge`, e.g. P_up and P_down): of the
  filled bands (in `topology.json` for every charge with several values) or of the lowest bands of every sector
  (`[polarization]` table, for spin bands that overlap in energy). Tutorials 23 (AFM Rice-Mele chain, Saez et al.,
  PRL 131, 226801 (2023)) and 24 (2D AFM Rice-Mele model, Vergara et al. 2024), checked against independent Bloch
  Hamiltonians.
* Thouless pump: `[pump]` varies any number of the input over one adiabatic cycle (`vary`, dotted paths) and gives
  the pumped charge from the polarization followed along the cycle (`analysis.thouless_pump`); tutorial 22 (Rice-Mele,
  Q = 1) checked against the Chern number of the (k, phi) torus.
* Topological phonons: Raman spin-phonon interaction (`[phonons] raman = h`, gauge form, exact sqrt(w^2+h^2) +- h),
  phonon Chern bands and phonon Hall effect; phonon angular momentum `analysis.phonon_angular_momentum` (Zhang-Niu),
  per band and in equilibrium. Tutorial 21 checks the Chern numbers against an independent equations-of-motion
  calculation.
* Berry phases of band groups (`analysis.wilson_loop`, `zak_phase`, `polarization`, `occupied_bands`): hybrid Wannier
  centres with the intracell positions included, for fermions and bosons (metric in the overlaps); `qkt check` and
  `topology.json` give the polarization of the filled bands of an insulator and the Chern number of every isolated
  band. Checked against exact Wannier centres (atomic limit, SSH), the quantized Zak phase, the 2D SSH model of Liu
  and Wakabayashi (tutorial 20) and Chern windings.
* Chern numbers by the Fukui-Hatsugai-Suzuki lattice method (integers on coarse grids; the curvature integral could
  round to a wrong integer); `qkt check` prints them, `qkt bands` writes `topology.json`.
* Gapless magnets (Goldstone modes) are accepted for every model type (the reduced collinear basis was refused).
* Tutorials (`tutorials/`): 19 tutorials, one per feature, each checked against a publication by `check.py`.

* Renamed to **Qinetic** (distribution `qinetic`, import `qinetic`, commands `qinetic` and `qkt`). `import qktmag`
  still works through a deprecation alias that returns the very same modules. New logo (`docs/logo/`).

* Input schema (`inputs/schema.py`): every table and key with its type, default, unit and meaning; values are
  checked before any calculation; the reference `docs/input_reference.md` is generated from it (`qkt schema`).
* Units in the input file: `"2.5 meV"`, `"10 K"`, `"1.2 THz"`, `"10 ps"`, `"2 T"`; in experiments `"0.03 mm"`,
  `tau = "200 fs"` (one name for the relaxation time). One module for constants and conversions (`qinetic.units`).
  Outputs gain a `T_K` column when the energy unit is known and `meta.json` explains every CSV column.
* Renamed keys (old names still work, with a note): `force_relaxation` (was `relaxation`), `relax_order` (was
  `[flake]/[heater] relaxed`), `heater_harmonics` (was `[bulk] heater`).
* Input checks and messages: unknown tables and keys are reported with a suggestion (`[field] bz` -> "did you mean
  'Bz'?"; they used to be ignored silently); errors are one line instead of a traceback (`--debug` for the full one);
  `[units] temperature` must be "K" (with `energy_meV`) or "code"; `qkt --version`; `qkt check` no longer creates the
  output folder and labels collinear spin and magnon-phonon models correctly.
* Provenance: every output folder gets `input.toml` (a copy of the input) and `meta.json` (version, commit, machine,
  date, command, units, normalisation); `qkt bands` also writes `bands.csv`.
* Fixes: nan deep below the gap in the semiclassical Berry-curvature dipole and the Kuwabara-Nasu formulas
  (overflow-free Bose derivatives); spin observables of models without a spin charge (phonons) raise instead of
  returning zero; the symmetry analysis of magnon-phonon hybrids now checks the masses, springs and magnetoelastic
  tensors (the group could come out too large); light vertices are rebuilt when the light coupling of the model is
  replaced after the grid was built (the cached minimal-coupling vertices were used); virtual experiments keep the
  imaginary part of complex signals (lock-in quadrature, `<key>_imag`).
* Tests: only `tests/` is collected (the benchmark quick tests broke `pytest` from the root, and with it CI); golden
  numbers of eight small models (`tests/regression/`); every example builds and has no unknown keys; CLI tests.

* Virtual experiments from the input file: `[[experiment]]` tables (neutron, nv, edge, lockin, nonlocal,
  spin_seebeck, photodetector) run by `qkt run` (`experiments/runners.py`; example `mnps3_experiments.toml`, test).

* Magnon-phonon hybrids (`models/magnetoelastic.py`, `[[magnetoelastic]]`): spin waves and phonons coupled by a
  term linear in both, in one bosonic BdG problem (magnon polarons); anticrossings, hybrid Chern numbers and the
  thermal Hall effect they produce (tests; example `square_fm_magnon_polarons.toml`). First interspecies model.

* Light engine: `gamma2` (damping of the second-order density matrix, default gamma); couplings other than the
  Aharonov-Casher phase from the input file, `[light] coupling = "zeeman_z"` (g factors per site) or `"striction"`
  (exchange-striction bonds), matching the vertices of the Ishizuka-Sato and Fujiwara et al. benchmarks (test);
  example `afm_chain_zeeman_light.toml`.
* Rectangular k grids, `QKTGrid(N=(N1, N2))` / `N = [N1, N2]` in the input: a chain on N x 1 gives the N x N result
  (test), about N times cheaper.

* Virtual experiments (`qinetic.experiments`): 2-omega lock-in Hall bar, spin Nernst edge accumulation, nonlocal
  Pt transport, longitudinal spin Seebeck effect, neutron S(q, omega), NV relaxometry and the detection of
  light-driven currents; each with tests and benchmarks against published results (`docs/experiments_roadmap.md`).
* `colpa_grid`: the normalization of T documented (T^dag eta T = diag(1/L)); amplitudes need sqrt(|L|).

* Benchmarks (`benchmarks/`): published magnon responses reproduced with documented parameters and provenance
  (Zyuzin-Kovalev, Cheng-Okamoto-Xiao, Kondo-Akagi, Ishizuka-Sato, Owerre, Mook-Henk-Mertig, Chern-Zhang-Kim,
  Ghader, Neumann-Mook-Henk-Mertig); `REPORT.md`, `registry.toml`, `references.bib`; `analysis.provenance`.
* Analytic dM/dT in the transport Hall coefficient (the finite difference failed far below the gap: -28 % at
  T = 0.02 for the honeycomb ferromagnet); c1, c2 at vanishing occupation.
* Field-gradient drive (`drive = "zeeman"`, linear order): spin and heat currents driven by grad B, with the spin
  magnetization removed from the heat coefficient; Onsager `sigma^heat_xy = T alpha^spin_xy` holds (test).
* tau^1 at second order is now the transport coefficient (as in Kondo and Akagi, PRR 4, 013186 (2022)): the curl of
  the magnetization of the tau-linear Drude distribution is removed (`tau1_magnetization`, default: follows
  `transport`). For the paper's strained antiferromagnet the spin dipole changes from -0.0079 (local) to +0.0134;
  the heat dipole with field and strain from -0.0014 to -0.0017. `tau1_magnetization = false` gives the local current.

* Commensurate multilayers (`[layers]`: `number`, `stacking` or `shifts`, `interlayer_distance`, `sliding`, `spins`;
  `models/layers.py`): the monolayer is stacked on the same Bravais lattice; sites gain a height and a layer index
  (the symmetry analysis uses them). Intralayer couplings are copied to every layer; interlayer ones join all pairs
  within a 3D `cutoff`, decaying with `decay_length` (or `strain_decay`, `strain_exponent`), for spins, phonons
  (central springs) and quadratic models. Tests: one layer = monolayer, decoupled layers add up, interlayer order
  and inversion, sliding breaks C3, phonon acoustic and interlayer modes, and the zero-field magnon thermal Hall
  effect of the compensated AB bilayer with antiparallel Néel layers. Example `afm_bilayer_sliding.toml`.

* Uniform strain (`[strain]`: `tensor`, `uniaxial` with `angle` and `poisson`, `biaxial`, `shear`;
  `models/strain.py`): the lattice is deformed and every coupling follows its bond length (`strain_exponent`,
  `strain_decay`; phonon springs `gruneisen`), for spins, phonons and quadratic models alike. Bonds are chosen on the
  undeformed lattice. Tests: bond lengths and couplings, Grueneisen scaling of phonon frequencies, hopping decay, and
  the symmetry lowering with the strain dipole of the trefoil (odd in the strain). Example `afm_honeycomb_strain.toml`.

## 0.5.0 (2026-12-23)

* Symmetry analysis (`qinetic.symmetry`, `qkt symmetry input.toml`): the magnetic point group of a spin, phonon or
  quadratic model, found by checking every lattice-compatible operation (with and without time reversal) on the
  data that define the model; the spin point group of spin models (spin rotations independent of the lattice); and
  Neumann's principle for the linear and second-order tensors per power of tau. Tests: the Néel antiferromagnet
  (24 operations; the trefoil; no tau^1), field (Hall opens), strain (C3 broken), no DMI (Theta = T C2x(spin) kills
  the Drude and intrinsic terms), phonons (time reversal), and the computed tensors vanish wherever symmetry forbids.

* `type = "exchange"`: general 3x3 exchange tensors, in the crystal frame (`J`, `Jz`, `Jxx` ... `Jzz`), in the cubic
  frame of Kitaev materials (`frame = "kitaev"`: `J`, `K`, `Gamma`, `Gamma_p`, bond type from the bond direction) or
  explicit per bond. `heisenberg` and `dmi` remain as shortcuts. Tests: `J` alone and `J = Jz` equal Heisenberg;
  components equal XXZ; an explicit antisymmetric tensor equals the DMI; the Kitaev magnet in a [111] field has
  magnon Chern numbers -+1 (McClarty et al.), and a Gamma term drives them to zero.
* `[model] hamiltonian = "spins" | "quadratic"` and `statistics` ("bose"; "fermi" with the next version).
  `models/quadratic.py`: quadratic boson models from `[[onsite]]`, `[[hopping]]` (complex), `[[pairing]]` and
  `[charges]`. Tests: the ferromagnet and the Néel antiferromagnet written as quadratic models reproduce their bands,
  thermal Hall and second-order coefficients; a model without a spin charge runs the heat responses.
* Examples `kitaev_honeycomb.toml` and `bosons_quadratic.toml`.
* `hamiltonian = "phonons"` (`models/phonons.py`): harmonic phonons from masses and force constants (springs
  `longitudinal`, `transverse`, `out_of_plane` on shells or bonds, or explicit 3x3 blocks; acoustic sum rule),
  displacements `xyz`, `xy` or `z`, as a bosonic BdG model for the same engine. Tests: exact square-lattice dispersion,
  independence of the reference frequency, three acoustic branches, C3; for hBN-like phonons time reversal forbids the
  thermal Hall effect and the tau^2, tau^0 second-order terms, C3 the Berry dipole, and strain opens it.
  Example `phonons_hbn.toml`.

* Layered package (no change of results; every output file is identical): `models` (QuadraticModel and Species, the
  contract every builder returns; lattices; spin builders), `engines` (kinetic, statistics, diagonalize, collisions,
  optics, responses), `geometries` (ribbons, tori, flakes, heater), `analysis`, `inputs`, `exporters` (tables,
  figures) and `cli` (main, runners). The flat modules of earlier versions remain as aliases.
* `QuadraticModel.summary()` and its display in Jupyter; the library no longer forces the matplotlib backend (only
  the command line does), so figures appear inline in notebooks. `python -m qinetic.cli` works.

## 0.4.0 (2026-12-23)

* Several single-ion anisotropies (`[[anisotropy]]` tables; `noncollinear.anisotropy_terms`), e.g. an easy axis z and
  a weaker easy axis x. `noncollinear.minimize_spins` (L-BFGS on free vectors, then projected descent to a given
  torque) and `noncollinear.ground_state` (lowest of several starts; `[lattice] relax = "global"`). Test: the
  two-sublattice spin-flop and saturation fields and the canting angle of the honeycomb antiferromagnet.

* `realspace.RelaxedFlake`: finite pieces (any lattice, optional shape) whose classical order is relaxed site by site
  with free edges, then expanded in spin waves in the local frame of every site. `[flake] relaxed = true`,
  `radius = R`. Tests: a collinear order gives the bonds of `Flake` (on-site energies differ by J S per missing bond:
  physical free edge); in the canted phase the interior follows the bulk canting and the edge cants differently.

* Energy-dependent relaxation `tau(eps)`: `alpha` (Gilbert, `G_n = 1/tau + 2 alpha |eps_n|`) or any `rate(|eps|)`,
  pair rate `(G_n + G_m)/2`, in `flake_steady`, `ribbon_profile`, `ribbon_cross_profile` and `torus_profile`
  (`[flake] alpha`). Tests: a constant rate reproduces the default exactly; energy continuity holds with Gilbert damping.

* New module `qinetic.heater`: `FlakeResponse` (first-order map from site temperatures to the heat the magnons hand
  to the lattice; Weyl or Kubo-Mori local equilibrium; tau(eps); an energy-conserving magnon-magnon channel with a
  self-consistent magnon temperature), `laplacian` and `heat_balance` (self-consistent lattice temperature of a
  heated membrane, GMRES). CLI table `[heater]` (both domains; even and odd parts; harmonics per ring). Tests:
  Weyl map = `flake_steady` for a linear profile; Kubo-Mori Onsager reciprocity with Gilbert damping to 1e-12;
  energy conservation of the magnon-magnon channel; the odd temperature of a heated disk is pure cos 3phi.

* `analysis.heat_harmonics` (c3, s3, c1, s1 of the deposited-heat operator; `[bulk] heater = true`) and
  `analysis.heater_radial` (continuum three-fold pattern of a membrane, radial Green function with the rim at T0,
  orders P and P^2). Tests: the Néel model gives only c3; a uniaxial strain opens c1 and keeps s3 = s1 = 0.

* Examples `afm_honeycomb_field.toml` (canted phase above the spin-flop, relaxed disk) and
  `afm_honeycomb_heater.toml` (harmonics and the self-consistent heater).

* Fix `realspace.ribbon_finite_q`: the deposited energy is real-linear in the profile, so the physical amplitude of
  e^{ikx} is (L_k + conj(L_{-k}))/2; with complex hoppings (DMI) L_{-k} != conj(L_k) and the previous result had a
  spurious term ~ 1/k in quantities divided by k^2.

* `realspace.ribbon_finite_q` (first-order response to a profile modulated along the ribbon, solved at finite k) and
  `analysis.edge_coefficient_finite_q` (edge coefficient from the heat deposited next to the edge). Test: conduction
  in phase, edge coefficient in quadrature, equal to the edge current of the uniform ribbon up to O(a/l).

* `realspace.flake_steady(..., profile=s)`: any temperature profile T0 + g s(r) (e.g. a local heater), with the Weyl
  local equilibrium at pair midpoints; de / tau is then the map of heat delivered to the lattice. Test: a linear
  profile reproduces the gradient, and the cos 3 phi heating around a heater changes sign with the Neel domain.

* `analysis.ribbon_edge_decomposition`: net current of a strip = interior coefficient + d/dT of the edge currents
  of the previous order (exact for W -> infinity). Test: universal at first order (equals interior + dM/dT), edge
  dependent at second order.

* `Ribbon(..., edge_onsite=(delta, which))`: extra on-site energy on the edge rows or outermost sites. Test: the net
  linear thermal Hall current of a wide ribbon is edge independent, the net second-order transverse current is not.

* `analysis.gradient_expansion`: local current `sigma T' + mu T'' + kappa T'^2` to second order in gradients, exact in
  tau, in the Weyl (midpoint) and site conventions of the local density; the site values reproduce ribbons exactly,
  and `kappa = d mu / dT` (the second-order local current is a total derivative). Tests.

* Exact velocity operators and light vertices: V = D_k K, W, X from the Bloch table (no finite differences). The
  paper's coefficients change only in the 7th digit, but light responses that vanish by symmetry are now exactly
  zero (a finite-difference residue ~1e-4 at N = 48 remained before, e.g. the injection current of the Neel AFM
  under circular light, decaying as N^-4).
* Light for non-collinear orders: Aharonov-Casher (Meier-Loss) vertices from the bond exchange rotated about z
  (`noncollinear._light_vertices`), used by `photocurrent`, `absorption` and `flake_light`; identical to minimal
  coupling for collinear orders (test); warning for one-magnon (electromagnon) coupling, not included.
* Flakes: the spin accumulation delta <S_i . spin_axis> is reported also for non-collinear orders (only spin bond
  currents are undefined there).

* Non-collinear orders (`noncollinear.py`): rotated local frames, spherical components n^a = (e^-/sqrt2, e^+/sqrt2,
  e^3), `calJ^ab = n^a_i . J_ij . n^b_j`, bosonic BdG (`nambu = 1/2`, Colpa diagonalisation, degenerate bands resolved
  by S^z when it is conserved). Input: `directions` or `angles`, `relax = true` (classical relaxation), in-plane DMI
  `Dp` or explicit DMI vectors, anisotropy `axis`, field vector `B`, `[model] bdg`, `spin_axis`. Checks: classical
  stationary point, stability with Goldstone modes (shifted k grid).
* Validation (`tests/test_noncollinear.py`): collinear limit identical to the reduced basis (Tables III-IV of the
  paper, Hall, magnetizations); triangular 120-degree dispersion; kagome q = 0 flat bands and D_z lift; umbrella
  canting of Elhajal et al.; example `kagome_afm_jarosite.toml`.
* Equilibrium magnetizations carry the `nambu` factor and band-resolved spin charges.
* Ribbons, tori and flakes for non-collinear (BdG) models: flake spin currents weighted by the spin charge of every
  component (nan when S^z is not conserved), `nambu` factor in the flake, outputs per physical site
  (`Flake.r_sites`); warning when the cut leaves edge spins off their classical stationary point
  (`noncollinear.edge_torque`); collinear-limit test for every finite geometry.
* Ribbon centre value from a linear fit at y = 0 (the slope from a linear Hall response no longer biases it), with
  a note when a linear transverse response makes the local profile differ from the bulk coefficient; `[ribbon] tau`
  may be a number.
* Example `kagome_afm_breathing.toml`: breathing kagome with the umbrella order (J1 != J2), nonreciprocal magnons and
  a second-order heat current, the first non-collinear case with a nonlinear response; finite-tau results in
  `bulk_<obs>_exact_tau.csv`, and `qkt run` warns when near-degenerate bands make the tau series ill-conditioned.

* Predefined lattices in `[lattice]`: `type = "square" | "square_neel" | "triangular" | "honeycomb" | "kagome" |
  "lieb"` (nearest-neighbour distance `a`); examples `kagome_fm.toml` and `lieb_ferrimagnet.toml`.
* Degenerate bands (flat bands): orbital moments averaged over each multiplet instead of diverging;
  `analysis.berry_curvature` and `analysis.chern_numbers`.
* `qkt bands`: high-symmetry path detected from the lattice (Gamma-M-K-Gamma, Gamma-X-M-Gamma).
* Clearer errors: spins vs sites count, DMI signs on bonds with two common neighbours.
* Automatic DMI signs from the bond's own equilateral triangle when there is no unique common nearest neighbour
  (down triangles of a breathing kagome lattice); example `kagome_breathing_fm.toml`: no inversion, reciprocal
  bands, so the second-order heat current is purely intrinsic (`kappa^(2) = 0`, `kappa^(0)` linear in the breathing).

## 0.3.0 (2026-12-13)

* Orbital angular momentum of the magnons (`orbital = true` in `[bulk]`; `analysis.orbital_moments`,
  `analysis.orbital_response`): Drude orbital current and branch-resolved polarization (SM of the paper).
* Flakes: net heat current through the central cut (energy pair current), with energy continuity.
* Force drive for spin: the tau^0 correction of the state (`transport = true`), and ribbons driven by Luttinger's
  potential for the spin current; both checked against each other.
* Temperatures in kelvin in the log when `[units] temperature = "K"`.
* Continuous integration (GitHub Actions, Python 3.9 and 3.12).
* `qinetic.literature` and `examples/reproductions/`: Fig. 5 of Kuwabara and Nasu (2026), Eqs. (89)-(91), and the
  curve of Varshney et al. (2023) on the same bands; force drive option `ordering = "varshney"`.
* `[torus]`: closed ribbon with a periodic temperature profile; zero net current, local coefficient (`j^W` at
  `tau = 0`, bulk as `(q l)^2 -> 0`).
* Curved temperature profiles (torus, ribbon plateau) use the Weyl local equilibrium at pair midpoints.
* `[units]` for spin currents (J/m); `[bulk] ordering` read from the input file.
* Ribbons: `direction = "across"` (current along the gradient, `realspace.ribbon_cross_profile`), with pair-current
  fluxes through cuts as a conservation check; `examples/afm_armchair_ribbon.toml` (Fig. 3 geometry).
* `analysis.kappa0_geometry`: metric / metric dipole / dispersion / rest split of the whole `kappa^(0)` (Fig. 2g of
  the paper), added to `decompose` for heat.

## 0.2.0 (2026-12-13)

* Force drive: `relaxation = "same"` (default; every order relaxes at `1/tau`, as the temperature gradient) or
  `"adiabatic"` (order `n` at `n/tau`, Varshney *et al.*). Version 0.1.0 used the adiabatic convention only, which
  halves the second-order Drude term of the force.
* `qinetic.analysis`: `kappa0` by sectors (`decompose`), second order at finite `tau` without expansion (`exact_tau`),
  currents in W/m (`[units]`, temperatures in kelvin), equilibrium magnetization profile of ribbons, plateau
  temperature profile (`profile = "plateau"`), net spin current through a cut of a flake.
* `examples/mnps3.toml`: `D2 = 0.01` meV and currents in W/m, as in the paper.
* Tests: gradient versus force with the same rate, Table III (sectors), finite `tau`, ribbon magnetization, MnPS3.
* Citation: G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Pure nonlinear transverse magnon heat current in a
  honeycomb antiferromagnet at zero field* (2026).

## 0.1.0 (2026-11-09)

* First release.
