# Qinetic 0.6 → 1.0: refactor plan

Synthesis of four audits (`01_physics_core.md`, `02_user_facing.md`, `03_geometries_experiments.md`,
`04_release_onboarding.md`). Every stage is small, keeps the test suite green and is committed separately; the
numbers of the paper and of the benchmarks must not change (stage 0 makes that checkable).

## Guiding principles

1. **The user states the physics, the code does the rest** (as `sliding = [0, 0.3]` and the rotated local frames).
2. **Fail loudly, early and helpfully**: every input is validated before any physics; no silent defaults.
3. **Every output describes itself**: units, normalisation, conventions, input copy and provenance.
4. **One way to do each thing**: one BdG assembler, one set of constants, one metal-contact model.
5. **Layers only point downwards**: inputs → models → engines → observables → exporters.

## Verified before writing this plan

| finding | source | check |
|---|---|---|
| `pytest` from the repo root fails (16 collection errors from `benchmarks/*/quick_test.py`); CI runs exactly `pytest -q` | 04 | reproduced: 212 collected, 16 errors |
| `semiclassical_bcd` gives NaN for E/T ≳ 710 (`-exp(x)/expm1(x)**2`, kinetic.py:381) | 01 | reproduced |
| magnon-phonon hybrids are analysed by the symmetry module as pure spin models (group.py:97 keys on `classical`, which hybrids carry) | 03 | read in the code |
| light vertices cached on the grid with `hasattr` (optics.py:54,72): stale if the model changes afterwards | 01 | read in the code |
| metal contacts: `r_N = 2λ coth(d/2λ)/σ` (photocurrent) vs `λ coth(d/λ)/σ` (edge, nonlocal) | 03 | read; **physics to settle** (different definitions of μ_s may make both right) |

## Stage 0 — safety net (before touching any code)

- `testpaths = ["tests"]` in `pyproject.toml` (CI green again); fix the relative paths in `test_symmetry.py`.
- Golden numbers: a regression file with reference values for 6 small models (honeycomb FM/AFM, kagome, phonons
  hBN, quadratic bosons, magnon polarons) × (bands, linear, second order, light) and for the CLI outputs of every
  example TOML (`examples smoke test`, 21 files, coarse grids).
- Mark the slow tests; CI runs the fast set on every push, the slow set nightly/manually.

## Stage 1 — quick wins (bugs and honesty; days)

| item | area |
|---|---|
| stable BCD weight (`-exp(-x)/expm1(-x)**2` form) and test at low T | physics |
| error instead of 0 when a charge (e.g. spin of phonons) does not exist | physics |
| symmetry: include phonon and magnetoelastic data for hybrids | symmetry |
| keep complex outputs (lock-in quadrature Y) in `run_all` | experiments |
| `main()` catches every error and prints one clear line (no tracebacks for typos, types, missing files) | CLI |
| unknown keys: warning with "did you mean …" (error from 0.7) | inputs |
| `[units] temperature` accepts only valid values; T column labelled with its unit | inputs/outputs |
| every run folder gets `input.toml` copy + `meta.json` (provenance.py already exists) + log | outputs |
| `qkt bands` writes a CSV; `qkt --version`; per-subcommand help; `qkt check` label fix | CLI |
| README: version, headline (quasiparticles), missing keys, clone URL after the GitHub rename | docs |

## Stage 2 — one schema, units and naming (user layer)

- `inputs/schema.py`: declarative description of every table and key (type, default, unit, doc, aliases).
  Validation before physics, suggestions, deprecation notes; it also generates the TOML reference page.
- Units: strings such as `"10 K"`, `"2 T"`, `"10 ps"`, `"5 meV"`; plain numbers stay in code units. One
  `units.py` with all constants (today in six places).
- Consistent names: one relaxation-time key (`tau`, with unit), one interface key, `relax*` disambiguated,
  `[bulk] heater` renamed. Old names keep working as aliases with a deprecation note.
- Output headers carry units and normalisation (per cell vs per area made explicit and uniform).

## Stage 3 — physics core architecture

- Strict layering: the light engine stops reading TOML (optics.py:240).
- One BdG assembler (`models/bdg.py`) used by spins, phonons, quadratic and hybrids (today written four times).
- Split `QKTGrid` into `Bands` (grid + diagonalisation + vertices), `Statistics` (Bose/Fermi, μ),
  `Drive` objects (gradient, force, zeeman, light, …) and `Observable` objects (heat, spin, number, …); `QKTGrid`
  stays as a thin compatibility wrapper.
- Engines use `Species`/charges instead of `model["..."]` dicts; no caches with `hasattr` (explicit invalidation).
- Magic numbers become named parameters (`tau_inf`, finite-difference steps; use exact derivatives where available).

## Stage 4 — experiments and real space

- One `HeavyMetal` contact (replaces `MetalContact`, `PtContact`, `PtDetector`) after a cross-test settles the
  backflow formula and the θ_SH default.
- Thin `Experiment` interface: device parameters in lab units → model response → `Signal` (value, unit, uncertainty)
  → optional comparison with measured data; material presets (MnPS3, YIG, …) as data files.
- Lock-in: heater/probe positions from the input; 1ω/2ω labelled by the current frequency.
- `FiniteSystem` (sparse H, bond list, site tags) under ribbons, tori and flakes; one solver loop instead of four;
  lead export (H00, H01) — the entry point for Landauer–Büttiker.

## Stage 5 — public Python API (mirrors the TOML)

```python
import qinetic as qk
m = qk.load("examples/afm_honeycomb.toml")          # or qk.spins.honeycomb(J=1, D=0.3, ...)
b = m.bands(N=120)
r = m.response(drive="gradient", observable="heat", order=2, T="20 K", tau="10 ps")
r.value, r.unit, r.meta                              # self-describing result
m.experiment("lockin", ...).signal()                 # V, with units
```

`qk.run("input.toml")` = `qkt run`. The runners are split into compute (returns results) and export (writes files).

## Stage 6 — release 0.6.0 / 1.0

- Packaging: single-source version, classifiers, project URLs, `CITATION.cff`, `codemeta.json`, Zenodo DOI.
- Docs site (MkDocs Material + mkdocstrings): 5-minute start; theory and conventions; TOML reference (generated);
  API reference; tutorials for theorists and for experimentalists; verification report.
- Benchmarks: one status source (registry `expected` + `report.json` verdict), automatic verification report,
  provenance re-runs from a clean commit (all 21, cluster), uniform figure names.
- CI: Linux + macOS, Python 3.9–3.12, ruff/pre-commit; large binary files (Blender, images) out of the git history
  or in Git LFS.

## New physics enabled by the refactor

| topic | needs stage | entry point |
|---|---|---|
| magnon viscosity | 3 | velocity-gradient `Drive` + stress `Observable` (stress vertex from the bond-length dependence already in `strain.py`) |
| fermions | 3 | `Statistics` with Fermi occupations and μ; audit of every Bose-only formula (optics, magnetisation, Kubo-Mori) |
| interspecies collisions | 3 | collision operator per species pair instead of one τ |
| Landauer–Büttiker | 4 | `FiniteSystem` + leads → T(ω) = Tr[Γ_L G Γ_R G†] |
| BEC (thermodynamics) | 3 | μ → gap, condensate fraction in `Statistics` |

## Suggested order and size

Stage 0 and 1 first (≈ one week; immediately useful, low risk). Stages 2 and 3 are the core of the refactor and can
run in parallel because they touch different layers. Stage 4 after 3. Release 0.6.0 after stage 2 (user-visible
gains); 1.0 after stages 3–5, when the API is declared stable.
