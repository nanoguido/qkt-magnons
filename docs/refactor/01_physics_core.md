# 01 — Physics core audit: `models/`, `engines/` and how they connect

Scope: `src/qinetic/models/` (incl. `spins/`), `src/qinetic/engines/`, the back-compat shims in `src/qinetic/*.py`, and the
points where `inputs/config.py` and `geometries/realspace.py` touch the core. Read-only audit, 2026-12-26.
Tags: **[F]** = fact checked in the code (file:line), **[O]** = opinion / design proposal. Priority: **H / M / L**.

---

## 1. Actual architecture and data flow

```
TOML ─► inputs/config.model_from_config ──► models/* builders ──► QuadraticModel (hoppings{R: H(R)}, Species)
                                                                       │
             engines/kinetic.QKTGrid(model, N, shift) ◄────────────────┘   (shift from inputs/config.grid_shift)
               ├─ H(k) = Σ_R H(R) e^{ik·R}, K = η H
               ├─ diagonalize: eigh (η = 1) | colpa_grid (bdg) | np.linalg.eig (reduced collinear basis)
               ├─ V_a = η D_a H from the Bloch table (exact), Q = η S^z
               ├─ N0, DT (drives), first/second_order, realgrad_series (Wigner), current(kind)
               └─ optics.py: _light_vertices / photocurrent / absorption (cached on the grid object)
                       │
             engines/responses.py: linear / second_order / magnetization / light  → coefficients per cell
```

Key objects **[F]**:

| Layer | Object | Where |
|---|---|---|
| Lattice | `Lattice` (2D, basis, `z`/`layer` for stacks), `preset()` | `models/lattice.py:16,111` |
| Contract | `Species(statistics, metric, charges, nambu, mu)`, `QuadraticModel(lattice, hoppings, positions, species, bdg, directions, classical, light, extra)` | `models/model.py:24,45` |
| Builders | collinear `build_model` (reduced basis, `η = diag(s)`), non-collinear `build_model` (BdG, local frames, light vertices), `build_quadratic`, `build_phonons`, `couple` (magnon–phonon), `stack`/`deform` (geometry only) | `spins/collinear.py:122`, `spins/noncollinear.py:233`, `quadratic.py:23`, `phonons.py:37`, `magnetoelastic.py:42`, `layers.py:25`, `strain.py:45` |
| Diagonalization | `colpa_grid` (descending, T†HT = 1 normalization), `colpa` (single matrix, ascending) | `engines/diagonalize.py:12,51` |
| Statistics | `bose`, `fermi`, `w_occ`, `w_occ_dT` | `engines/statistics.py` |
| Collisions | `relaxation_rate`, `mode_rates`, `pair_den`, `kubo_mori_weights` | `engines/collisions.py` |
| Kinetic | `QKTGrid` (everything: grid, diagonalization, vertices, drives, solver, currents) + `band_curvature`, `linear_MM`, `semiclassical_bcd` | `engines/kinetic.py:56–393` |
| Light | `absorption`, `photocurrent`, `helicity_current`, `set_zeeman_light`, `set_striction_light` | `engines/optics.py` |
| Coefficients | `linear`, `second_order`, `magnetization`, `drude_magnetization_dT`, `moyal_tensor`, `light` | `engines/responses.py` |

Shims **[F]**: `qinetic/{lswt,engine,responses,noncollinear,lattice,config,realspace,heater,literature,plotting}.py` each
replace themselves in `sys.modules` by the new module (e.g. `lswt.py:5`). `kinetic.py:34–36,392` additionally re-exports
`bose, fermi, w_occ, w_occ_dT, _colpa, relaxation_rate, absorption, photocurrent, _light_vertices, _vertex_derivatives, _trace`
"for earlier code", and `responses.py` calls optics through that re-export (`E.photocurrent`, `responses.py:272`).
`src/qktmag` aliases the whole package via a meta-path finder. All of this is sound but should be the *only* compat layer.

The good part **[O]**: the `QuadraticModel` contract is the right abstraction — every builder ends in a Bloch table plus a
metric, the kinetic engine is gauge-covariant with exact k-derivatives from that table (`kinetic.py:40–53`), and the
non-collinear builder's "state directions, the code does the frames" design is exactly the user-facing style to keep.

---

## 2. Coupling, layering and consistency problems

### H — layering / hidden dependencies
1. **Engine imports the input layer** [F]: `engines/optics.py:240` `from ..inputs import config as C` inside
   `set_striction_light`, which rebuilds a model from a TOML dict. This inverts the documented one-way order
   (`__init__.py:3`). The function also mutates `model.light` (`optics.py:230,247`).
2. **Generic BdG assembly lives in a spin module** [F]: `_bloch` (BdG blocks + hermiticity check) is private to
   `spins/noncollinear.py:167` but imported by `quadratic.py:20`, `phonons.py:24`, `magnetoelastic.py:29`. Phonons depend
   on spin code. The block accumulator is re-implemented four times (`noncollinear._acc:145`, `quadratic.acc:38`,
   `magnetoelastic.acc:66`, `phonons.add:54`), and the hermiticity check twice (`noncollinear.py:176`, `quadratic.py:60`).
3. **Engines use the dict-compat interface, not the contract** [F]: `QKTGrid` reads `model["metric"]`, `model["pos"]`,
   `model["H"]`, `model.get("Sz")`, `model.get("stat")`, `model.get("bdg")` (`kinetic.py:65–108,169,254`);
   `realspace.py` has 27 such accesses. Only `charges["spin"]` is visible to engines (alias `Sz`, `model.py:93`); any
   other charge in `Species.charges` (e.g. `number` from `build_quadratic`) is unreachable.
4. **`H` override vs Bloch table desync** [F]: `model["H"] = f` sets `_H_override` (`model.py:120`), but `QKTGrid` takes
   velocities from `model.get("hoppings")` (`kinetic.py:101–103`) and optics vertices too (`optics.py:55`). With an
   override, energies come from `f` and velocities from the stale table — silently inconsistent. `tests/test_model.py:29`
   exercises the override.
5. **Mutable caches hung on the grid** [F]: `_light_vertices` / `_vertex_derivatives` store `g._lv`, `g._Wv`, `g._Xv` via
   `hasattr` (`optics.py:54,72`). Calling `set_zeeman_light(model, …)` after the grid exists leaves the stale vertices.
6. **Spin-model data in the generic contract** [F]: `QuadraticModel.directions/classical/light` (`model.py:64–66`) are
   spin-specific; `realspace._warn_edges` and `noncollinear.edge_torque:286` read `model["classical"]`. The hybrid model
   copies `classical` from the magnon part but drops `light` (`magnetoelastic.py:95`), so it silently falls back to
   minimal coupling `K(k+A)` (`optics.py:74–77`) — a Peierls coupling of neutral phonons. [O] The default light vertex
   should be an explicit property of each species, not an implicit fallback.

### H — god objects / functions
7. **`QKTGrid`** (`kinetic.py:56–332`) mixes k-mesh, diagonalization strategy, vertex construction, statistics dispatch,
   four drive forms, the solver (series and exact) and the observables. Drives (`'luttinger'|'varshney'|'zeeman'`) and
   observables (`'heat'|'spin'`) are string branches inside methods (`DT:173`, `current:189`).
8. **`responses.second_order` / `linear`** (`responses.py:119,212`) branch on drive strings and inline physics
   (the force-drive heat correction in `linear`, `responses.py:150–158`, re-derives pieces of `magnetization`).
9. **`inputs/config._model_from_config`** (`config.py:495–594`) decides the physics (reduced vs BdG via `_needs_bdg:282`,
   relaxation, layer tiling) — a model-layer decision living in the input layer. Same for `grid_shift`/`check_stability`
   (`config.py:597,606`), which experiments call to build grids (`experiments/runners.py:104`).

### M — duplicated logic
10. Berry curvature computed twice with different formulas: `kinetic.band_curvature:348` (`1j*(R0 R1ᵀ − R1 R0ᵀ)`) and
    `responses.geometry:32` (`−2 Im`). Both are fine, but there should be one.
11. `magnetization` and `drude_magnetization_dT` (`responses.py:40,70`) duplicate the spin-conservation check, the band
    charge extraction and the `I0/I1` integrals.
12. Projected steepest descent appears in `relax_directions:309` and inside `minimize_spins:342` (same `0.3/scale` step).
13. `colpa` vs `colpa_grid` return opposite orderings (ascending vs descending, `diagonalize.py:40` vs `:56`).
14. The reduced collinear basis (`bdg=False`, `η = diag(±1)`) goes through the general non-Hermitian `np.linalg.eig` +
    `inv(T)` (`kinetic.py:90–96`) even though `H > 0` and `colpa_grid` applies; degeneracy resolution exists only for BdG.
    [O] Probably harmless for the paper models, but it is the main production path; worth one test and unification.
15. Relaxation in the bulk engine is a hard-coded scalar `n/tau` (`solve_exact:158`, the `Pd/G` series); the richer
    `mode_rates`/`pair_den` (Gilbert, `rate(ε)`) exist in `collisions.py` but are used only by `geometries/`.
16. Two public functions named `build_model` with incompatible signatures (`spins, interactions` vs `dirs, bonds`), and
    two bond types (`Interaction` with `nu` signs, `Bond` with 3×3 tensors). `kane_mele_nu` lives in `collinear.py` but is a
    lattice utility.

### M — units, normalization, sign conventions
17. **Per-cell vs per-area** [F]: `responses.linear/second_order` multiply by `cell_area` ("per unit cell",
    `responses.py:5,128`), `responses.light` returns `g.current` values, i.e. per unit area (`responses.py:269–275`).
    One result module, two normalizations.
18. **Spin sign chain** [F]: collinear `charges["spin"] = −η` (`collinear.py:170`), non-collinear `Sz = diag(−n·axis)` on
    both Nambu blocks (`noncollinear.py:274`), engine `Q = η Sz` (`kinetic.py:107`), responses flip with `_sign('spin') = −1`
    (`responses.py:25`) and band charges `q = −diag(T⁻¹QT)` (`responses.py:58`). The tests do check reduced ≡ BdG, but the
    convention is spread over five places with three minus signs. [O] Document it once (a `conventions.md` + a
    `Species.describe()`), and make sign choices data, not code.
19. Engine is strictly 2D: `for a in (0, 1)`, `np.eye(2)`, `(2,2,2)` tensors everywhere; positions are `(d, 2)`.

### M — magic numbers [F]
`tau_inf=200.0` to emulate τ→∞ (`responses.py:188`); finite differences `h=1e-6` (`collisions.py:46`), `h=1e-5`
(`optics.py:188`), `h=1e-4 T` (`kinetic.py:257`) although analytic derivatives exist (`statistics.w_occ_dT`);
degeneracy split `W + 1e-4 X` and commutator tolerance `1e-9` (`diagonalize.py:33–34`); `degen_tol=1e-7`
(`kinetic.py:59`); RNG seeds `12345`, `2024`, kick `1e-3`, step `0.3`, `maxiter=200000` (`noncollinear.py:316,326,350,385`);
`stationarity` tol `1e-6` (`noncollinear.py:234`); `nmax=4` neighbour search box (`lattice.py:62`, `layers.py:57`).

### L — correctness / hygiene
20. **`semiclassical_bcd` overflows** [F, checked numerically]: `drho = −exp(x)/expm1(x)²/T` (`kinetic.py:381`) is `nan`
    for `E/T ≈ 800` (inf/inf). Use `−n(1+n)/T`.
21. **Silent zero spin current** [F]: models without a spin charge get `Q = 0` (`kinetic.py:106–107`), so
    `observable="spin"` on phonons returns 0 instead of an error. `realspace.Ribbon/Flake` instead crash with `KeyError`
    on `model["Sz"]` (`realspace.py` ~line 84, 371).
22. Stale text: "magnon Hamiltonians", "Adapted from the research engine…" (`kinetic.py:2–6`); empty section
    "sliding bilayer (manuscript Eq. 2.8)" (`kinetic.py:388`); collinear docstring "Returns the model dict used by
    qinetic.engine.QKTGrid" (`collinear.py:130`); `occ` docstring dated 2026-11-05 (`kinetic.py:167`).
23. `colpa_grid` normalization `T†ηT = diag(1/L)` is documented (`diagonalize.py:14`) but is a trap for anyone wanting
    Bogoliubov amplitudes; `experiments/neutron` rescales by hand.

---

## 3. What blocks the planned physics

| Target | Blocking points [F] | What is needed [O] |
|---|---|---|
| **Fermions** | `Species` allows `'fermi'` but: `build_quadratic` raises (`quadratic.py:31`); config refuses fermions for spins/phonons (fine); `occ` and `_dT_N0` dispatch on stat (`kinetic.py:169,254`) but **every other occupation is hard Bose**: `optics.absorption/photocurrent` (`optics.py:24,136,189`), `responses.magnetization` closed forms with `Li2` (`responses.py:61–65`), `linear_MM` `c1/c2` (`kinetic.py:336–370`), `kubo_mori_weights` (`collisions.py:49`), `realspace.occupations`. "Vacuum part" of signed-energy Bose has no fermionic analogue; `nambu=1/2` BdG for superconductors needs Fermi of signed energies. `mu` in `Species` is never read. | A `Statistics` object (`occ`, `docc_dE`, `docc_dT`, `d2occ_dT2`, `entropy_integrals` for magnetization) passed to every engine function; closed forms registered per statistics, generic numeric fallback otherwise. |
| **Several species + interspecies collisions** | One `Species` per model; the hybrid merges magnons and phonons into one para-unitary problem and keeps the split only in `extra` (`magnetoelastic.py:97`). The solver's τ-series (`second_order`, `realgrad_series` return `tau2/tau1/tau0`) **assumes one constant τ**; collisions are a scalar. Bose + Fermi cannot share one metric. | `MultiModel` = list of `(QuadraticModel, label)` + couplings; per-band species labels (projectors) on the `Bands`; a `Collisions` operator `Γ[ρ]` acting on the qp-basis density matrix (RTA per species, relaxation to a common local equilibrium with energy exchange, later Boltzmann kernels). Keep the τ-series as a fast path valid only for scalar RTA; general path = exact solve. |
| **Velocity-gradient drive (viscosity)** | Drives are string branches in `QKTGrid.DT` (`kinetic.py:173`) and `_drift` (`:262`), each a hand-written source. | `Drive` protocol: `source(bands, X, order) -> matrix`. A velocity gradient `∂_a u_b` enters as `−(1/2){k_b, V_a}`-type source on the Wigner function (local drift with momentum shift); `realgrad_series` already has the right structure (drift + Moyal) and can be generalized from `T(r)` to `u(r)`. |
| **Stress tensor observable** | Observables are `kind ∈ {'heat','spin'}` (`kinetic.py:189`, `optics.py:168–180`, `responses._sign`). | `Observable` protocol: one-body density `O(k)` → current `½{O, V_a}`; stress `T_ab = ∂H/∂ε_ab` from a **weighted Bloch derivative** of the table: `bloch_derivative` already multiplies `H(R)` by `i d_a` (`kinetic.py:50–51`); generalize to `H(R) · f(d)` and reuse `strain.bond_scale` for the coupling–length dependence (`strain.py:51`). Nice synergy with the existing strain module. |
| **Landauer–Büttiker / NEGF on real-space geometries** | Real-space Hamiltonians are assembled twice (`Ribbon.H`, `Flake.place`, `realspace.py` 116, 386) with spin-specific checks; no lead/self-energy concept; `colpa` (single matrix) is the only real-space diagonalizer. | A `RealSpace` builder (cells → sparse `H`, metric, positions, site map) shared by ribbon/flake/torus/NEGF; leads = semi-infinite periodic copies of the same `QuadraticModel` (surface Green's function by decimation); bosonic NEGF uses `η` (Caroli formula with `η G`). Engine package `engines/transport_lb.py` that consumes only `RealSpace` + `Statistics`. |

---

## 4. Proposed target public API (this layer)

```python
import qinetic as qk

# --- models (all return qk.Model, the current QuadraticModel renamed/aliased)
m = qk.Model.from_toml("input.toml")                     # same path as the CLI
m = qk.spins.honeycomb_neel(J=1.0, K=-0.05, S=1)          # one-line presets for experimentalists
m = qk.spins.build(lattice, directions=..., bonds=..., anisotropy=..., field=...)   # single entry; reduced basis chosen automatically
m = qk.phonons.build(lattice, masses, springs)  ;  hyb = qk.couple(m, ph, magnetoelastic=...)
m.species            # Species(statistics=Bose(), metric, charges={'spin': ..., ...}, sectors={'magnon': slice, ...})
m.conventions()      # printed: units, sign of J, spin counted as -ħz, normalization of outputs

# --- bands (diagonalization result, cached and immutable)
b = m.bands(N=120, shift="auto")                         # qk.Bands: energies, states (para-unitary option), charges
b.berry_curvature(); b.quantum_metric(); b.gap(); b.plot(path="GKMG")

# --- responses
r = m.response(drive=qk.drives.TemperatureGradient(), observable="heat",
               order=2, T=0.5, collisions=qk.RTA(tau=10.0), N=120)
r.tensor       # labelled array [c, a, b], with .units, .normalization ('per cell'), .convention
r.parts        # {'drude': ..., 'bcd': ..., 'intrinsic': ..., 'magnetization': ...}
m.response(drive=qk.drives.Light(omega=1.2, pol="circular+"), observable="spin")
```

Internals [O]: `Model` (data) → `Bands` (KGrid + diagonalization + `Statistics`) → `Vertices` (V, W, X, light, stress;
explicit cache keyed on the model's hash) → `Solver(drive, collisions)` → `Observable.expect(ρ)`. `QKTGrid` survives as a
thin façade over these for old scripts; `responses.linear/second_order` become thin wrappers over `Model.response`.

---

## 5. Incremental refactor plan (each step keeps the suite green)

0. **Golden values first** (H). Add `tests/test_golden_core.py`: for 6 small models (collinear Néel honeycomb, FM kagome
   + DMI, non-collinear canted, phonons, magnon–phonon, quadratic BdG), N ≈ 24, store `linear`, `second_order`
   (both drives), `magnetization`, `light` at one ω to 1e-10. Every later step must reproduce them.
1. **Move BdG assembly** (H, pure move): `models/bdg.py` with `accumulate`, `assemble_bdg(M, P, dim, lat)`,
   `check_hermitian`; keep `noncollinear._bloch = assemble_bdg`. Replace the four accumulators.
2. **Remove engine→inputs import** (H): move `set_striction_light`/`set_zeeman_light` to `models/light.py`; striction
   receives a built model/table from the caller (config). Re-export from `optics` for compat.
3. **Engines read the contract** (H): replace `model["metric"|"pos"|"Sz"|"stat"|"nambu"]` in `engines/` and
   `geometries/` by `model.species.*`/`model.positions`; dict access stays for users. Make `model["H"] = f` raise unless
   hoppings are also given, or have `QKTGrid` use finite-difference velocities when `_H_override` is set (fixes item 4).
4. **One geometry module** (M): `engines/geometry.py` with Berry curvature, quantum metric, band charges, conservation
   check; move `band_curvature`, `linear_MM`, `semiclassical_bcd`, `_c1`, `_c2` out of `kinetic.py`; fix the BCD overflow.
5. **`Statistics` objects** (H for fermions): `Bose`, `Fermi(mu)` with analytic derivatives; route every `bose(...)` in
   optics/responses/collisions/realspace through `g.stats`; replace the three finite-difference steps. Closed-form
   magnetization stays Bose-only behind `stats.magnetization_integrals` (Fermi: implement or raise clearly).
6. **Explicit vertex cache** (M): `Vertices` object owned by the grid, built lazily, invalidated when `model.light`
   changes (or the model made immutable after build).
7. **`Observable` and `Drive` registries** (H for viscosity): strings map to objects (`'heat'`, `'spin'`, any charge
   name); `current()` and `DT()` delegate. Add `number` current for quadratic models as the first new observable, then
   `Stress`. Error on missing charges (item 21).
8. **Collisions operator** (H for interspecies): `RTA(tau)`, `Gilbert(alpha)`, `RateFunction(f)`, `PerSector({...})`;
   the bulk exact solver uses `pair_den`; the τ-series is used only when collisions is a scalar RTA.
9. **Result objects with units/normalization** (M): unify per-cell vs per-area; attach convention metadata.
10. **Model-level decisions out of config** (M): `_needs_bdg`, `grid_shift`, `check_stability` → `qk.spins.build` /
    `Model.check_stability()` / `Bands(shift="auto")`.
11. **Sectors and `MultiModel`** (M): species labels per component; then interspecies RTA.
12. **`RealSpace` builder** shared by ribbon/flake/torus (M), then `engines/transport_lb.py` (L for this release).

Steps 1–3, 5 and 7 are mechanical and small; 8 and 11 are the ones that touch physics and need new tests (e.g. two
identical species with an interspecies rate must reproduce the single-species result).

---

## 6. Quick wins (≤ 1 hour each)

- Fix `semiclassical_bcd` overflow: `drho = -bose(e,T)*(1+bose(e,T))/T` (`kinetic.py:381`). [F bug]
- Raise a clear error for `observable="spin"` when the model has no spin charge (`kinetic.py:106`). [F]
- Name the magic numbers as module constants with a one-line rationale; expose `tau_inf` (`responses.py:188`).
- Replace finite differences by `w_occ_dT` / `dn/dE = −n(1+n)/T` (`collisions.py:50`, `optics.py:189`).
- Delete stale comments/docstrings (`kinetic.py:2–6, 167, 388`; `collinear.py:130`).
- Move `kane_mele_nu` to `models/lattice.py` (re-export from collinear).
- Share one `_spin_charges_qp(g)` helper in `responses.py` (items 11).
- `colpa_grid(..., paraunitary=False)` flag returning `T†ηT = η` columns for users who need amplitudes.
- Add a `Species.describe()` / `QuadraticModel.summary()` line stating the spin sign convention and output normalization.
- Add `__all__` to `engines/__init__.py` and `models/__init__.py` listing the public names; mark `_`-prefixed re-exports in
  `kinetic.py:392` as compat-only.

---

### Facts vs opinions summary
Verified by reading/running: items 1–6, 10–21, the BCD `nan` (run locally, `E/T = 800`), the per-cell vs per-area
mismatch, the stale-velocity path with `H` override, hard-coded Bose calls in optics/responses/collisions. Opinions: the
target API, the Drive/Observable/Collisions/Statistics decomposition, the MultiModel route for interspecies collisions,
the stress-tensor-from-strain idea, and the suggestion to move the reduced collinear basis to `colpa_grid` (needs a test
before acting).
