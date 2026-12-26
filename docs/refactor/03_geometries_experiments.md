# 03 — Geometries, virtual experiments, symmetry: pre-refactor audit

Scope: `src/qinetic/geometries/` (realspace.py 655 lines, heater.py 186), `src/qinetic/experiments/` (2.6k lines,
8 modules + runners.py), `src/qinetic/symmetry/` (group.py 245, neumann.py 108). Read-only audit; only
`tests/test_symmetry.py` was run (9 passed, 1.2 s).

Labels: **[V]** verified in the code (file:line given), **[O]** opinion / design judgement, **[H]** hypothesis I
did not check numerically. Priority: **H**igh / **M**edium / **L**ow.

---

## 1. Structure and data flow

### geometries/
* `realspace.py` holds three geometry classes and the solvers that use them, in one module:
  `Ribbon` (periodic along a1, optional torus closure and edge on-site terms, :71), `Flake` (rectangular Nx×Ny
  cells, :358), `RelaxedFlake` (BdG spins, classical order relaxed site by site, arbitrary `keep` mask, :401). The
  solvers are free functions: `ribbon_profile` (:136), `torus_profile` (:181), `ribbon_cross_profile` (:228),
  `ribbon_force_profile` (:284), `ribbon_finite_q` (:337), `flake_steady` (:519), `flake_light` (:603).
* `heater.py`: `FlakeResponse` (linear map site temperatures v → heat q per site, :54), `laplacian` (:146),
  `heat_balance` (GMRES, :163). It works on any object that duck-types `H, eta, r, r_sites, site, nambu, x0, y0`
  (docstring :56) — the only place this "finite system" interface is written down.
* Top-level `qinetic/realspace.py` and `qinetic/heater.py` are `sys.modules` aliases to the 0.5 layout
  (`realspace.py:1-5`); `tests/test_realspace.py:4` still imports through the alias.

**Internals reached [V]:** `engines.kinetic` (`w_occ`, `w_occ_dT`, `bose`, `relaxation_rate`; realspace.py:23,
45, 291, 632), `engines.collisions` (`pair_den`, `mode_rates`, `pair_rates`, `kubo_mori_weights`; realspace.py:25,
heater.py:35-40, 85), `engines.diagonalize.colpa`. Models are read through the legacy dict aliases of
`QuadraticModel.__getitem__` (`model["metric"]`, `["hoppings"]`, `["Sz"]`, `["pos"]`; models/model.py:93-108).
`RelaxedFlake` uses the private `noncollinear._add_bonds` (realspace.py:493) and the raw `classical` dict
(`bonds`, `terms`, `B`, `S`, `quantum_anisotropy`), and re-implements the single-ion quantum terms of the
spin-wave builder (:495-504) — a second copy of physics that lives in `models/spins/noncollinear.py`.

### experiments/
Two layers per set-up: (a) a physics module with SI dataclasses and closed forms, plus an `*_from_engine`
adapter that pulls coefficients from a `QKTGrid`; (b) one function in `runners.py` that parses a TOML
`[[experiment]]` table, calls (a), returns `(dict, matplotlib figure)`; `run_all` (runners.py:224) writes
`experiment_<k>_<type>.json/.png`. Called from `cli/main.py:154`.

| module | engine call | grid internals used [V] |
|---|---|---|
| lockin_2omega | `responses.second_order`, `responses.linear`, `g.linear_realgrad` (:199-206) | `cell_area` |
| edge_accumulation | `responses.linear` ×2 (:249-250) | `to_qp, Q, K, L, V, meas, cell_area, nambu` (:218-232) |
| nonlocal_pt | `responses.linear` ×3 (:225-229), `band_boltzmann` | same + `offmask` (:168-196) |
| spin_seebeck | via `nonlocal_pt.bulk_from_engine`; `field_sweep` rebuilds the model from cfg (:109) | `g.L` |
| photocurrent_detection | `optics.photocurrent`, `optics.absorption` | — |
| neutron | `diagonalize.colpa_grid`, `model["H"]`, `model["classical"]` | — |
| nv_relaxometry | `neutron.structure_factor`, `noncollinear.local_frame` | `model["lattice"]` |

So the "public" engine surface the experiments need is small (`responses.linear/second_order`, `optics.*`,
LSWT modes) but five of seven modules also do their own band sums on grid arrays.

### symmetry/
`group.Structure` extracts invariant data from a model (spins / phonons / quadratic, group.py:87-121);
`magnetic_point_group` and `spin_point_group` enumerate candidate (R, θ) and test invariance (:199, :221);
`neumann.allowed/relations/table` project response tensors per power of τ (neumann.py:49-108); `report` builds
the text (symmetry/__init__.py:43). Exposed to users only via `qkt symmetry input.toml` → `symmetry.txt`
(cli/main.py:112-137).

---

## 2. Duplication across the seven experiments; a common interface?

### Verified duplication [V]
1. **Physical constants defined six times:** `analysis/tools.py:27-29`, `runners.py:20-22`,
   `photocurrent_detection.py:63-72`, `nv_relaxometry.py:47-56`, `edge_accumulation.py:58`, and
   `nonlocal_pt.py:55` (from `scipy.constants`). Values agree today (CODATA 2018), but there is no single source.
2. **Code-unit conversions written four ways:** `runners._code_T/_code_tau` (:32-37),
   `photocurrent_detection.temperature_to_code/photon_energy_to_code` (:102-113),
   `analysis.tools.temperature_to_code` (:421), and inline `K_B*T/E0`, `tau*E0/HBAR` in `bulk_from_engine` (:221-222)
   and `lswt_spectral` (nv :157).
3. **Inconsistent adapter signatures (H):** `lockin.tensors_from_engine` and `edge.coefficients_from_engine` take
   T and τ **in code units** plus `energy_meV, length_A`; `nonlocal.bulk_from_engine` and `lsse_from_engine` take
   T in **K**, τ in **s** and `energy_unit` in **J**; `nv.relaxation_rate` takes T in K and units in J/m;
   `photocurrent` uses `energy_meV, length_A` but `layer_spacing` in m. The runner hides this, but anyone using
   the Python API will get wrong numbers silently by mixing conventions.
4. **Three heavy-metal (Pt) models** for the same physics: `edge_accumulation.MetalContact` (:93; G_s in
   1/(J m² s), μ in J, Z_e = λ coth(d/λ)/σ_e with σ_e = σ_c/4e²), `nonlocal_pt.PtContact` (:65; g_s in S/m², μ in
   V, G_N = (fσ/λ) tanh(t/λ), f = 1/2), `photocurrent_detection.PtDetector` (:312; g_r in m⁻², r_N = 2λ coth(d/2λ)/σ).
   Defaults differ too: θ_SH 0.1 / 0.11 / 0.08, λ 1.5 / 1.5 / 1.4 nm, σ 2e6 / 2e6 / 4e6 S/m (edge runner overrides
   to 5e6, runners.py:117). Note the back-flow argument coth(d/λ) vs coth(d/2λ): I did not settle whether these are
   equivalent after the convention changes **[H]** — there is no cross-test.
5. **Band-diagonal Boltzmann sums twice:** `edge.spin_susceptibility` / `spin_conductivity_boltzmann`
   (:215-232) duplicate `nonlocal_pt.band_boltzmann` (:177) including the spin-charge extraction (`_spin_charges`).
6. `neutron.bose` (:107) duplicates `engines.kinetic.bose`; `neutron._colpa_safe` (:140) rescales the engine's
   Colpa normalisation — a second Colpa convention in the package.
7. **Runner boiler-plate**: every runner repeats `_units(cfg)`, `QKTGrid(model, N=ex.get("N",90), shift=...)`,
   a `PtContact` built from a `pt` sub-table (twice identically, :165 and :188), and figure code.

### Inconsistent TOML keys [V] (H)
Same quantity, different keys: momentum relaxation time `tau_ps` (edge :105, lockin :137) vs `tau_s` (nonlocal
:167, spin_seebeck :190) vs `gamma` in energy units (photodetector :210); spin diffusion length `lambda_um` (edge)
vs `lambda_m_um` (nonlocal, LSSE); interface parameter `G_s_over_chi` (edge, units m/s — not a lab quantity) vs
`g_s` in S/m² (nonlocal) vs `g_r` (photodetector, not exposed). Default temperatures: 0, 10, 30, 150, 10 K.
Unknown keys are silently ignored (`ex.get` everywhere), so a typo like `tau_ps` in a nonlocal table is lost.

### Recommendation: a thin common interface [O]
Yes, but keep it thin — the physics modules are good and should stay function-based. Proposed shape:

```python
@dataclass
class Signal:                      # what every experiment returns
    name: str; values: np.ndarray; unit: str
    axes: dict[str, tuple[np.ndarray, str]]     # e.g. {"T": (..., "K"), "d": (..., "m")}
    parts: dict[str, np.ndarray] = {}           # e.g. linear / second-order / background
    params: dict = {}                           # echoed inputs (SI), plus provenance.metadata()

class Experiment(Protocol):
    type: ClassVar[str]                         # TOML `type`
    Params: ClassVar[type]                      # dataclass; field metadata carries the lab unit ("um", "ps")
    def coefficients(self, model, units: ModelUnits, p) -> dict   # engine step, returns SI
    def device(self, coeffs, p) -> Signal                          # pure SI device model
    def compare(self, sig, data_file) -> dict   # optional: residuals vs measured CSV
```
`Params` with unit metadata lets one generic parser convert lab units, reject unknown keys and print a
parameter table; `coefficients`/`device` split exactly matches what modules already do internally (engine
adapter vs closed forms), so this is mostly moving code, not rewriting it. Add `qinetic/units.py` holding
constants (from `scipy.constants`) and `ModelUnits(energy_meV, length_A, layer_spacing_A)` with
`T_to_code`, `tau_to_code`, `per_cell_to_sheet`, `sheet_to_bulk`, and the spin-current conventions (ħ-number
current, J/m², charge-equivalent A/m²) written once. Add one `HeavyMetal` dataclass used by edge, nonlocal, LSSE
and photodetector, with conversions between g_r, g_s and G_s.

---

## 3. How experimental-facing is it?

**What works [V]:** device inputs mostly in lab units through the runner (K, µm, nm, ps, µA, Ω, Hz, GHz, T,
V/m); outputs in K (lock-in ΔT), V (ISHE), V/K (LSSE), 1/s (NV), Ω/m. Each module cites its reference model
(CPBDW, Zhang–Cheng, Chatterjee, Vaidya) and benchmarks exist. Docstrings state conventions (peak vs rms for
the lock-in, lockin_2omega.py:36).

**Gaps:**
* **(H) Phase lost:** `run_all` stores only the real part of complex arrays (runners.py:236). The lock-in
  2ω signal (`dT_perp_2w`) loses its quadrature (Y) component and the user cannot see it.
* **(H) No units or inputs in the output JSON**; `analysis/provenance.py` exists but is not called by
  experiments (only imported in `analysis/__init__.py:6`). Key suffixes are inconsistent (`d_m`, `heights_m`,
  `y_m` vs `T`, `omega`, `angles`).
* **(M) Model units leak to the user:** neutron path in Cartesian inverse *model* length units (not r.l.u. or
  Å⁻¹) with a `+1e-6` shift hack (runners.py:61), energies and `fwhm` in model units, intensity in arbitrary
  units; photodetector `omega` and `gamma` in model energy units (runners.py:200, 210) while frequency is natural
  for THz work; magnetic field in model energy units (spin_seebeck.field_sweep) not tesla.
* **(M) Hard-wired device geometry in the lock-in runner** (runners.py:146-150): heater fixed at 0.95L–L over
  the full width, probes at x = 0.5L and 0.3–0.7L, `sink`/`g_sub` not exposed; and the 2ω power harmonic is
  relabelled as m = 1 by mutating the dataclass (`:148`), so "2w" in the output is relative to the *power*
  frequency, not the current frequency — undocumented and easy to misread against Hirata-type data.
* **(M) Silently unused parameters:** nonlocal runner always passes `lambda_m` (default 2 µm, :169), so
  `alpha_G` (:168) never affects the result; `PtContact.length` defaults to 1 m so `V` is per metre and only
  `R_per_length` is saved; photodetector `Sample.sigma_m, lambda_m, L` (YIG defaults) are not exposed.
* **(M) No data comparison path** in runners: no `data = "file.csv"` overlay or residual; comparison lives only in
  `benchmarks/`.
* **(L) No material presets** (Pt, W, YIG, GGG): an experimentalist must know CPBDW's Table II.
* **Test gap [V]:** `tests/test_experiments_toml.py` drives only the types present in
  `examples/mnps3_experiments.toml` (neutron, edge, lockin). The `nv`, `nonlocal`, `spin_seebeck` and
  `photodetector` runners have no test.

---

## 4. Real-space geometry API vs Landauer–Büttiker / NEGF and site-resolved observables

**Assets [V]:** real-space BdG with metric η and Nambu bookkeeping (`site` maps components to physical sites,
`nambu` factor; realspace.py:377-379), bond currents with continuity checks (`flake_steady` :583-587,
`cont_err`), energy currents J^E_{r→i} (:577), cut currents, arbitrary site temperature profiles (callables)
and per-site temperature vectors (`FlakeResponse.F`), Ribbon Bloch blocks H(kx) — the natural lead object.

**What blocks LB/NEGF reuse:**
1. **(H) Dense matrices built in Python loops.** `Flake.H` is an M×M dense array (`place`, :384-391);
   `Ribbon.H` loops over hoppings×rows×orbitals (:114-130); `flake_steady` does a full Colpa diagonalisation.
   NEGF needs sparse H and block-tridiagonal slices along the transport direction.
2. **(H) No explicit site/bond graph.** Bonds are recovered from `|H| > 1e-12` (:563, :615); there are no
   site tags (lead, scattering region, edge, sublattice) and no `Lattice → Geometry` object. Each geometry
   class re-derives positions, η and charges independently (Ribbon :79-91, Flake :362-379, RelaxedFlake :427-515).
3. **(M) No principal-layer decomposition.** For leads one needs H00, H01 of a semi-infinite ribbon cut along the
   transport axis; Ribbon has the hopping table `t[(n1, n2)]` but exposes only H(kx). Hoppings with |n1| > 1 need
   supercells.
4. **(M) Shapes only through `RelaxedFlake.keep`**, which needs a BdG spin model (cli/runners.py:271-274); phonon and
   quadratic models only get rectangles. The `a1 ∥ x` restriction (`_check_a1`, :65) fixes the transport axis.
5. **(M) Solver duplication** limits reuse: the kx loop + Colpa + Weyl local equilibrium is copied in
   `ribbon_profile` (:162-163), `torus_profile` (:213-215), `ribbon_cross_profile` (:253-255), `flake_steady`
   (:548-550); `torus_profile` re-implements `Ribbon.H` (:200-211) instead of using `Ribbon(periodic=True).H`.

**Suggested target [O]:** a `FiniteSystem` dataclass (positions per site, component→site map, η, charges,
sparse H, `bonds` array with bond vectors, `tags: dict[str, mask]`, `nambu`) produced by builders
(`ribbon(...)`, `flake(shape=callable)`, `relaxed_flake(...)`). `flake_steady`, `flake_light` and
`FlakeResponse` accept it unchanged (they already duck-type these fields). An LB engine then adds
`Lead(H00, H01, eta, direction)` built from a ribbon slice, bosonic self-energies Σ_L(ω) with η, and
`G^R = (ω η − H − Σ)^{-1}`; observables (site occupation, bond currents) reuse the same `bonds` and `site`
mapping. Bond-current and continuity code should move to a shared `observables.py` used by both the kinetic
and the NEGF solvers.

---

## 5. Symmetry module

**Robust [V]:** exhaustive candidate search (rotations every 15°, mirrors, R_zz = ±1, θ = ±1; group.py:65-84),
site permutation via fractional coordinates, checks of moments, field, anisotropy and bond tensors; spin point
group as an extension; Neumann projection by group averaging + SVD (neumann.py:56-58); tests pass and include
"zeros are numerical zeros" (test_symmetry.py:60).

**Issues:**
* **(H) Magnon–phonon hybrids are analysed as pure spin models.** `Structure` takes the `spins` branch whenever
  `classical` is present (group.py:97); the hybrid builder sets `classical` *and* stores masses and
  `magnetoelastic` couplings in `extra` (models/magnetoelastic.py:95-99). Phonon force constants and the
  magnetoelastic tensor are never checked, so the reported group can be too large [V for the branch; the
  physical consequence is H].
* **(M) Spin axis hard-coded to z.** Spin-current parity uses `op.U[2, 2]` (neumann.py:19, 55) while models carry
  a configurable `spin_axis` (inputs/config.py:592; realspace.py:511). For in-plane spin axes the spin tables
  are about S^z, not the computed current.
* **(M) Absolute tolerance** `TOL = 1e-6` (group.py:21) on moments and couplings regardless of their scale; relaxed
  (canted) orders or couplings in large units can lose or gain operations **[H]**. No closure check: if a
  tolerance failure yields a non-group set, the "projector" in `allowed` is no longer idempotent and the tables
  are silently wrong. Suggest a relative tolerance and an `assert_closed(ops)`.
* **(M) Coverage:** only temperature-gradient drives of heat and S^z currents, orders 1–2. Light (polarisation
  tensors), Zeeman/force drives, rank-4 viscosity tensors and 3D lattices are out of scope.
* **(L) Exposure:** text only (`report`, `symmetry.txt`). No structured output (JSON of allowed components),
  no automatic check of engine results against the allowed pattern, and `relations` builds strings with a
  fragile `.replace("1 ", "", 1)` (neumann.py:86).

---

## 6. Incremental refactor plan (small safe steps, tests green after each)

Run after every step: `tests/test_experiments_*.py`, `test_realspace.py`, `test_heater.py`, `test_symmetry.py`.

**Phase A — quick wins (each < 1 h, no behaviour change unless stated)**
1. (H) `run_all`: store complex arrays as `{re, im}` (or `abs`, `phase`) instead of dropping `.imag`
   (runners.py:236). Behaviour change in the JSON only; update test_experiments_toml if it reads the key.
2. (H) Write `meta.json` (provenance.metadata with the experiment table and `[units]`) and a `units` map per
   output key next to each experiment JSON.
3. (H) Add a TOML smoke test for `nv`, `nonlocal`, `spin_seebeck`, `photodetector` (tiny N) — before touching them.
4. (H) Reject unknown keys per experiment type (a whitelist next to each runner) with a `ConfigError` listing
   valid keys.
5. (M) Fix silent parameters: expose `alpha_G`/`tau_mr` *or* `lambda_m_um` (error if both); expose Pt `length`,
   `current`; expose `Sample.sigma_m, lambda_m, L` in photodetector; make the lock-in drive explicit
   (`drive = "joule_ac" | "modulated"`) instead of mutating `power` (runners.py:148).
6. (M) Add a cross-test that the three Pt models give the same back-flow-corrected conductance and ISHE voltage
   for the same physical metal (this either confirms the conventions or exposes a factor).
7. (L) Point `tests/test_realspace.py` at `qinetic.geometries.realspace`; keep the alias for users.

**Phase B — units and shared materials**
8. Create `qinetic/units.py` (constants from `scipy.constants`, `ModelUnits`); replace the six constant blocks by
   imports (pure re-export first, so names like `nv_relaxometry.HBAR` still exist).
9. Unify adapter signatures: every `*_from_engine` takes `(g, T_K, tau_s, units: ModelUnits, ...)`. Keep the old
   signatures as thin wrappers with a `DeprecationWarning` for one release.
10. Introduce `HeavyMetal` (+ `Interface(g_r | g_s)`), make `MetalContact`, `PtContact`, `PtDetector` thin views
    of it; harmonise TOML keys (`tau_ps`, `lambda_m_um`, `pt = {g_s_S_per_m2, theta_SH, ...}`) with the old keys
    accepted for one release.
11. Merge the band-diagonal sums (`spin_susceptibility`, `spin_conductivity_boltzmann`, `band_boltzmann`) into one
    function in `engines/` (or `analysis/`) and call it from both modules.

**Phase C — Experiment interface**
12. Add `Signal` and the `Experiment` protocol; port one simple set-up first (`nv`), then `spin_seebeck`, then the
    others; `RUNNERS` becomes a registry built from the classes. Figures move to `exporters/figures.py`.
13. Optional `data = "measured.csv"` in `[[experiment]]`: overlay + residuals in the output.
14. Neutron in r.l.u. and meV (convert with the lattice and `ModelUnits`); photodetector frequency in THz;
    field sweeps in tesla via g μ_B.

**Phase D — geometry for new physics**
15. Factor `_kx_loop` / `weyl_local_eq(Tm, Ti, L, T, smid)` helpers out of the four ribbon/flake solvers;
    make `torus_profile` use `Ribbon(periodic=True)` (check numerically that the velocity vertex agrees:
    `dxb` vs `dx`, realspace.py:127 vs :209).
16. Introduce `FiniteSystem` (sparse H, bonds, tags) produced by the three builders; solvers accept it.
    Move bond/continuity observables to `geometries/observables.py`.
17. Add a generic `shape` callable to `Flake` (not only `RelaxedFlake`), and principal-layer export
    (`Ribbon.layers() -> H00, H01`) as the seed for a `transport/landauer.py` engine.
18. Move `RelaxedFlake`'s spin-wave construction into `models/spins/noncollinear.py` (public function) so the
    quantum-anisotropy convention lives in one place.

**Phase E — symmetry**
19. (H) Hybrids: extend `Structure` to check phonon blocks *and* magnetoelastic tensors when both are present;
    add a test where a magnetoelastic coupling breaks C3.
20. (M) Relative tolerance + group-closure assertion; spin parity along the model's `spin_axis`.
21. (L) JSON output of allowed components and an optional "symmetry check" of computed tensors in `qkt run`.

---

## Summary of priorities

| priority | item |
|---|---|
| H | complex outputs truncated to real (runners.py:236) |
| H | inconsistent unit conventions of `*_from_engine` (code vs SI temperature/time) |
| H | inconsistent / unchecked TOML keys; 4 runners untested |
| H | hybrid models analysed as pure spin models in symmetry (group.py:97) |
| H | dense, loop-built real-space H; no site/bond graph — blocks LB/NEGF |
| M | three Pt models with different conventions and defaults, no cross-test |
| M | constants in six places; no `units` module |
| M | lock-in runner geometry hard-wired and harmonic relabelling hack |
| M | symmetry: z spin axis hard-coded, absolute tolerance, no closure check |
| M | realspace solver duplication; RelaxedFlake copies spin-wave physics |
| L | neutron/photodetector user units; material presets; legacy import in tests |
