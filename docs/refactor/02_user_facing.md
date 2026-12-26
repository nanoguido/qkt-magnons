# 02 — User-facing layer: input schema, CLI, outputs, provenance

Scope: `src/qinetic/inputs/`, `src/qinetic/cli/`, `src/qinetic/exporters/`, `src/qinetic/analysis/{provenance,literature}.py`,
the flat shim modules `src/qinetic/*.py`, `src/qktmag/`, `pyproject.toml`, `README.md`, `CHANGELOG.md`, `examples/*.toml`.
State audited: working tree of 2026-12-26 (version string 0.5.0, CHANGELOG "Unreleased (0.6.0)").

Tags: **[V]** = verified (code read at the cited line, or command run on a copy under a temporary folder);
**[O]** = opinion / recommendation. Priority: **H** / **M** / **L**.

---

## 1. The TOML schema as implemented

### 1.1 Where each table is parsed

| table | parsed at | keys read (default) |
|---|---|---|
| `[model]` | `inputs/config.py:495-538` | `name` ("model"), `statistics` ("bose"), `hamiltonian` ("spins"), `S` (1.0), `quantum_anisotropy` (true), `bdg` (false, `:284`), `spin_axis` ([0,0,1], `:592`) |
| `[lattice]` | `config.py:113-151, 579` | `type` + `a` (1.0) **or** `a1`, `a2`, `sites`; `names`; exactly one of `spins` / `directions` / `angles` (degrees); `relax` (false / true / "global") |
| `[[interaction]]` | `config.py:67-104, 163-279, 352-378, 540-549` | `type` ∈ heisenberg/dmi/exchange; `shell` or `bonds`; filters `direction`, `sites`; `J`, `D`, `Dp`, `Jz`, `Jxx…Jzz`, `frame` ("crystal"/"kitaev"), `K`, `Gamma`, `Gamma_p`, `theta_z`; interlayer `layers`, `cutoff`, `decay_length`; strain `strain_exponent` / `strain_decay` / `gruneisen` (`models/strain.py:51`) |
| `[anisotropy]` / `[[anisotropy]]` | `config.py:550, 556-566` | `K` (scalar or per site), `axis` ([0,0,1]) |
| `[field]` | `config.py:551, 567-576` | `Bz` (scalar or per site) or `B` (3-vector or per site); **energy units** |
| `[strain]` | `models/strain.py:21-41` | `tensor`, `uniaxial`, `angle`, `poisson`, `biaxial`, `shear` (unknown keys rejected) |
| `[layers]` | `config.py:300-349`, `models/layers.py:25` | `number`, `stacking`, `shifts`, `interlayer_distance` (1.0), `sliding`, `spins`, `directions` (unknown keys rejected, `:306-309`) |
| quadratic: `[[onsite]]`, `[[hopping]]`, `[[pairing]]`, `[charges]` | `config.py:381-420` | `site`, `eps`; `bonds` rows of 5 or 6; interlayer `t` / `Delta` |
| phonons: `[phonons]`, `[[force]]` | `config.py:423-464` | `masses`, `directions` ("xyz"), `w0` (1.0); `longitudinal`, `transverse`, `out_of_plane`, or 13-entry `bonds` |
| `[[magnetoelastic]]` | `config.py:475-492` | `bonds` (13 entries) |
| `[calculation]` | `cli/main.py:142` | **only** `temperatures` (1.0): number, list or `{start, stop, num}` (`config.py:56-64`) |
| `[units]` | `cli/main.py:143-148`, `cli/runners.py:126-149`, `experiments/runners.py:26-29` | `energy_meV`, `length_A`, `temperature` ("code"), `tau_ps` ([10]), `gradT_K_per_um` (1), `phonon_sheet_conductance`, `layer_spacing_A` (6.5) |
| `[bulk]` | `cli/runners.py:21-37` | `N` (150), `observables` (["heat","spin"]), `drives` (["gradient"]), `orders` ([1,2]), `transport` (true), `tau` ([]), `relaxation` ("same"), `ordering` ("luttinger"), `decompose`, `exact_tau`, `component` ("x;yy"), `orbital`, `heater`, `tau1_magnetization` |
| `[torus]` | `runners.py:154-157` | `Ny` (120), `Nkx` (80), `tau` ([0,1]), `observables` (["heat"]) |
| `[ribbon]` | `runners.py:177-192` | `Ny` (80), `Nkx` (160), `tau` ([5]), `observables` (["heat"]), `drives`, `relaxation`, `direction` ("along"), `profile` ("linear"), `fade` (0.25) |
| `[flake]` | `runners.py:240-243, 264-275` | `Nx`, `Ny` (20), `tau` (5), `gradient_axis` ("y"), `alpha` (0), `relaxed`, `radius` |
| `[heater]` | `runners.py:299-306` | `radius` (20), `sigma` (R/6), `tau` (1), `alpha`, `local_eq` ("weyl"), `phonon_ratio` (1), `tau_mm`, `relaxed`, `Nx`, `Ny` |
| `[light]` | `runners.py:343-360` | `omega` (required), `polarization` (["x"]), `gamma` (0.05), `gamma2`, `coupling` ("ac"), `g`, `striction`, `observables` (["spin"]), `N` (120) |
| `[[experiment]]` | `experiments/runners.py:40-230` | `type` + ~50 per-type keys with unit suffixes (`T` in K, `tau_ps` / `tau_s`, `width_um`, `pt.thickness_nm`, …) |
| `[output]` | `cli/main.py:172`, `runners.py:119,234,259,338,383` | `folder`, `plots` (true) |

### 1.2 README vs code

- **[V][M]** The `[calculation]` docstring promises "geometry, temperatures, N, ..." (`config.py:31`); only `temperatures` is read (`main.py:142`, the sole reference to `"calculation"` in `src/`).
- **[V][M]** README calculation table (`README.md:350-357`) is incomplete: `[bulk] drives` lists `gradient`, `force` but not `zeeman` (the code accepts it, and the example block at `README.md:89` mentions it); `tau1_magnetization` is missing from the table; `[[experiment]]` has no table at all (README `:633-635` refers to the source code for parameters).
- **[V][L]** The `[light]` row (`README.md:406`) is detached from its table by ~45 lines of bullets: on GitHub it renders as a stray line of pipes.
- **[V][L]** README `[ribbon] tau (list)` — the code also accepts a scalar (`runners.py:179`); `[flake]`/`[heater]` `tau` is scalar only. Same key, two shapes.
- **[V][L]** Top-level docstring of `cli/main.py:4-8` and README `Quick start` agree with the implementation; `qkt symmetry` is in `argparse` choices (`main.py:166`).

### 1.3 Confusing / redundant / inconsistent naming [O, verified where cited]

1. **Three "relax" keys, three meanings** [V]: `[lattice] relax` (classical ground state, `config.py:579`), `[bulk]/[ribbon] relaxation` (switching convention of the force drive, `runners.py:30,181`), `[flake]/[heater] relaxed` (site-by-site classical relaxation of a finite piece, `runners.py:271,306`). → **M**: rename to `[lattice] relax`, `force_relaxation`, `[flake] relax_edges` (aliases kept).
2. **`[bulk] heater = true` vs table `[heater]`** [V] (`runners.py:36` vs `:295`): unrelated computations sharing a name. → `heater_harmonics = true`.
3. **Relaxation time spelled four ways**: `tau` (code units, list or scalar), `exact_tau`, `[units] tau_ps`, `[[experiment]] tau_ps` (`experiments/runners.py:105`) **and** `tau_s` (`:167`, `:190`). → **H** for the experiments (pick one: `tau_ps`).
4. **Temperatures**: code units in `[calculation]` unless `[units] temperature = "K"`; but `[[experiment]] T` is **always kelvin** (`experiments/runners.py:64,84,137,210`, `_code_T`). Two conventions in the same file. → **H**.
5. **Fields**: `[field] Bz` is an energy (−Bz S^z), no `g`, no Tesla option; `[light] g` is per-site g factors. Experimentalists will type Tesla. → **M** (units layer, §4).
6. **Grid sizes**: `N` (bulk, light), `Nkx`+`Ny` (ribbon, torus), `Nx`+`Ny` (flake, heater). `Ny` means "cells across" in a ribbon and "cells along y" in a flake. Acceptable, but should be documented in one place. → **L**.
7. **Defaults that differ across tables** [V]: `observables` = ["heat","spin"] (bulk), ["heat"] (ribbon, torus), ["spin"] (light); `tau` default 5.0 (ribbon, flake) vs 1.0 (heater) vs [0,1] (torus). → **L** (document, or make explicit in `qkt init` templates).
8. **`component = "x;yy"`** notation (`common.py:24-27`): compact but undocumented outside the README bullet; malformed values raise a raw `ValueError` (see §2).
9. Key-name style mixes `snake_case` with physics symbols (`Gamma_p`, `Jxx`, `Dp`, `K`) and unit suffixes (`energy_meV`, `gradT_K_per_um`). Physics symbols are fine; the unit suffixes are the main readability problem and motivate §4.3.

---

## 2. Validation and error messages (tests on copies of `examples/afm_honeycomb.toml`)

All runs used `python3 -m qinetic.cli <cmd> file.toml -o <tmp>/out_*` in a temporary folder. (`qkt` was not on the PATH of the interpreter in which `qinetic` is importable; the module entry point is equivalent.)

| broken input | what the user sees | exit | verdict |
|---|---|---|---|
| `[field] bz = 0.5` (lower case) | normal output, gap unchanged (0.781) | 0 | **[V] H — silently ignored; wrong physics** |
| `[model] spin = 2.5` (unknown key) | normal output | 0 | **[V] H — silently ignored** |
| `[lattice] spin = [1, 1]` extra key | normal output | 0 | **[V] H — silently ignored** |
| `[anisotrophy]` (typo in table name) | `input error: the magnon Hamiltonian is not positive … (add anisotropy or a field?)` | 2 | [V] M — misleading: points at physics, not the typo |
| `[bulck]` (typo, `qkt run`) | `nothing to run: add a [bulk] …` | **0** | [V] M — should be an error with a suggestion |
| `shel = 1` in `[[interaction]]` | `input error: [[interaction]] #1: give 'shell' or 'bonds'` | 2 | [V] good (no "did you mean") |
| `type = "Heisenberg"` | `unknown type 'Heisenberg' (use 'heisenberg' or 'dmi')` | 2 | [V] good, but omits `'exchange'` (`config.py:548`) |
| `spins = [1, -1, 1]` | `[lattice]: 3 spins given for 2 sites` | 2 | [V] good |
| missing `[lattice]` | `missing 'lattice' in [root]` | 2 | [V] OK ("[root]" is jargon) |
| `J = "one"`, `S = "1/2"` | Python traceback, `ValueError: could not convert string to float` | 1 | [V] H — traceback |
| TOML syntax error | traceback ending in `TOMLDecodeError … (at line 7, column 9)` | 1 | [V] H — the message is good, the traceback is not |
| nonexistent file | traceback, `FileNotFoundError` | 1 | [V] M |
| `temperatures = {start, stop}` (no `num`) | traceback, `KeyError: 'num'` (`config.py:63`) | 1 | [V] M |
| `[bulk] observables = ["Heat"]` | traceback from `engines/responses.py:27` after model build | 1 | [V] M — validated deep in the engine, not at input |
| `[bulk] drives = ["gradiant"]` | traceback from `responses.py:171` | 1 | [V] M |
| `[units] temperature = "kelvin"` | runs, temperatures silently taken in **code units** (`main.py:144`) | 0 | **[V] H — silent unit error** |

Further facts from code reading:

- **[V]** Only two places reject unknown keys: `[layers]` (`config.py:306-309`) and `[strain]` (`models/strain.py:28`). Everything else uses `dict.get(key, default)`, so any misspelled optional key falls back to its default without a word. This is the single most important user-facing risk.
- **[V]** `main.py:183` catches only `ConfigError`; every other exception (TypeError, ValueError, KeyError, TOMLDecodeError, FileNotFoundError) escapes as a traceback.
- **[V]** Validation of calculation tables happens lazily, inside the runners, after the (possibly expensive) model build and earlier tables: a typo in `[light]` is found only after `[bulk]` has finished. `qkt check` never looks at `[bulk]`, `[ribbon]`, `[light]`, `[units]`, `[[experiment]]`.
- **[V][L]** Message bug: `config.py:266` formats `f"[[interaction]] #{where}"` with `where = "interaction #k"` → "`[[interaction]] #interaction #1`".
- **[V][L]** `KeyError` paths: `[flake] gradient_axis` (`runners.py:242`, dict lookup), `[light] omega` (`:345`), `[light] g`/`striction` (`:353,356`), `[units] energy_meV` when `temperature = "K"` (`main.py:145`).

---

## 3. CLI ergonomics, outputs, provenance

### 3.1 CLI [V]
- `argparse` with one positional `command` (`main.py:166`): no per-subcommand help, no `--version`, no `--quiet/--verbose`, no `--dry-run`. `qkt -h` shows `{check,bands,run,symmetry}` without a one-line description of each (they exist only in the module docstring, `main.py:4-8`).
- Typo in the subcommand is handled well by argparse (`invalid choice: 'chek'`).
- **`qkt check` creates the output folder** (`main.py:174`) even though it writes nothing, and even when the input is invalid: every failed check above left an empty `out_*` folder. **[M]**
- Default folder: `-o` > `[output] folder` > `results/<input stem>`, relative to the **current directory**, not to the input file (`main.py:172-173`). All 22 examples set `folder = "results/<name>"`, so `qkt run examples/x.toml` from the repo root writes into `./results/` (there is also an `examples/results/` tree, presumably from runs started inside `examples/`). **[O][M]** Resolve relative folders against the input file's directory, or keep CWD but print the absolute path (the runners already print absolute paths when `-o` is absolute).
- `qkt check` on a collinear spin model prints `species : bose, number conserving, charges ['spin']` and labels the energies `bands` instead of listing spins up/down and `magnons` (`main.py:32-56`): the collinear builder does not set `model["directions"]`, so the branch at `:43-45` is unreachable for the README's own first example. **[V][M]**
- `qkt bands` writes only `bands.png/pdf`; **no data file** (k-path, energies). y-label "magnon energy" with no unit, also for phonons and quadratic models (`exporters/figures.py:39`). **[V][M]**
- Runs overwrite existing results without notice. **[O][L]**

### 3.2 Output layout [V]
`bulk.json` (a bare JSON list of rows), `bulk_<obs>_<drive>.csv`, `bulk_<obs>.png/pdf`, `ribbon.json`, `ribbon_profiles.*`, `flake.json`, `flake_maps.*`, `torus.json` (no figure), `heater.json`, `light.json`, `light_spectra.*`, `physical*.csv`, `experiment_<n>_<type>.json/.png`, `symmetry.txt`. Observations:
- **CSV headers carry no units or conventions**: `T,linear_hall,linear_hall_local,linear_drude_xx`; second order columns are `second_n=2_x;yy` (`exporters/tables.py:59`) — `=` and `;` inside column names are awkward for spreadsheets and pandas. **[V][M]**
- **With `[units] temperature = "K"` the log prints "T = [10 K, 20 K]" but the CSV and JSON store `T = 0.8617…` in code units** with no indication (run `run_unitsK`). **[V][H]**
- Per-cell vs per-area: bulk coefficients are per unit cell (README `:441`), light outputs per unit area (README `:406`), literature formulas per unit area (`analysis/literature.py:11-12`). None of this is written into the output files. **[V][H]**
- Complex numbers become `[re, im]` lists (`tables.py:19-20`), indistinguishable from a 2-vector in JSON. Experiments drop imaginary parts entirely (`experiments/runners.py:236-237`: `.real` if complex). **[V][M]**
- JSON is not self-describing: no schema version, no model summary, no units. **[V][M]**
- Figures: x-labels `$k_BT$`, `$\hbar\omega$`, "y (lattice units)" with no energy unit, even when `[units]` is present. **[V][L]**

### 3.3 Provenance [V]
- `analysis/provenance.py` (version, git commit, dirty flag, Python/numpy/scipy versions, host, Slurm, date, inputs → `meta.json`) exists but **is not called by the CLI** (no reference outside `analysis/`; only the benchmarks use it). A `qkt run` folder contains no record of the input, the code version or the date. **[H]**: this is the cheapest, highest-value fix.
- The stdout log (warnings about near-degenerate bands, convergence notes, timings) is not saved to the folder. **[M]**
- Version is duplicated: `pyproject.toml:7` and `src/qinetic/__init__.py:23` (both 0.5.0) while `CHANGELOG.md:3` already describes 0.6.0 including the rename. **[V][M]** Use `importlib.metadata.version("qinetic")` or a single `_version.py` read by setuptools (`dynamic = ["version"]`).
- Physical constants are defined twice (`analysis/tools` `MEV, KB` and `experiments/runners.py:20-22`). **[V][L]**

### 3.4 Shims and packaging [V]
- `import qktmag.config` returns the identical module and warns once (`DeprecationWarning`) — tested, works; `from qktmag import QKTGrid` works. Flat aliases `qinetic.engine`, `qinetic.config`, … are `sys.modules` swaps without warning (`src/qinetic/engine.py:1-5`). **[O][L]** Add a `DeprecationWarning` to the flat aliases before 1.0, or declare them permanent public names; decide which.
- No `qktmag` console script; if old cluster scripts call a `qktmag` command they will fail (unknown — check `~/magnon_qkt` jobs). **[L]**
- `pyproject.toml`: no `[project.urls]`, `classifiers`, `keywords`; `license = { text = "MIT" }` is the deprecated table form (PEP 639: `license = "MIT"`, `license-files`); no `docs`/`dev` extras; `tomli` dependency correct. **[L]**

---

## 4. Proposed improved schema and CLI (backward compatible)

### 4.1 Declarative schema + validation pass [O][H]
Introduce `inputs/schema.py`: one dict per table, `key -> Spec(type, default, units, choices, doc, aliases, deprecated)`. A single `validate(cfg) -> (cfg_normalized, warnings)` runs **before any physics**, and:
- rejects unknown tables/keys with `difflib.get_close_matches`: `[field]: unknown key 'bz' — did you mean 'Bz'?`; `unknown table [bulck] — did you mean [bulk]?`;
- coerces and type-checks (`S = "1/2"` → `[model] S: expected a number, got "1/2"`), checks choices (`observables`, `drives`, `coupling`, `temperature`, `gradient_axis`, `profile`…) and shapes (per-site lists vs number of sites);
- maps aliases to canonical names and emits `DeprecationWarning`-style notes once (`relaxation` → `force_relaxation`, `[bulk] heater` → `heater_harmonics`, `tau_s` → `tau_ps` with conversion);
- returns the *normalized* config, which is also what gets written to the output folder (§4.4).

The same schema generates the README key tables and `qkt init` templates, ending README/code drift (§1.2). The `[layers]`/`[strain]` whitelists are the precedent; `[[experiment]]` per-type specs fit naturally (`type` selects a sub-schema).

### 4.2 CLI [O]
```
qkt init <template> [-o file.toml]     # afm-honeycomb | fm-honeycomb | kitaev | phonons | bilayer | experiment-mnps3 ...
qkt check input.toml                   # + validates ALL tables, prints the plan of `run` (tables, grid sizes, est. cost)
qkt bands input.toml                   # + bands.csv (k-path distance, k, energies, labels)
qkt run   input.toml [--only bulk,light] [--dry-run] [--force]
qkt symmetry input.toml
qkt schema [table]                     # prints keys, defaults, units, docs from the schema
qkt --version
```
Use `argparse` subparsers so each command has its own `-h`. A top-level `try` turns every exception into `error: …` (exit 2 for input errors, 1 for internal errors) with `--traceback` to see the stack.

### 4.3 Units [O][H]
Today's `[units]` is a post-processing table with unit-suffixed keys. Proposal: values may carry units as strings or a `{value, unit}` pair, parsed once at validation:
```toml
[units]
energy = "1 meV"        # the unit of the couplings (alias: energy_meV = 1.0)
length = "3.51 Å"       # alias: length_A
[calculation]
temperatures = { start = "5 K", stop = "80 K", num = 16 }   # plain numbers keep meaning "code units"
[field]
B = ["0 T", "0 T", "2 T"]
g = 2.0                 # needed to turn tesla into energy; error if missing
[bulk]
tau = ["10 ps"]
```
Rules: a plain number is always in code units (backward compatible); a string with a unit requires `[units] energy`/`length` and is converted; outputs carry both code-unit and SI columns (`T_code`, `T_K`). This also fixes §2's silent `temperature = "kelvin"` and §1.3 items 3–5. A ~60-line parser over a fixed table of units (meV, eV, K, T, ps, fs, s, Å, nm, µm/um, K/um) is enough; no dependency needed.

### 4.4 Self-describing outputs [O][H]
Every run folder gets: `input.toml` (verbatim copy), `input.normalized.toml` (after defaults/aliases), `meta.json` (`provenance.metadata` + command line + wall time + schema version), `run.log` (tee of stdout). CSVs get a commented header block (`# qinetic 0.6.0 | quantity: kappa^(n)_{c;ab}, per unit cell, j_c = -Σ τ^n κ d_aT d_bT | T in J1/k_B`) and safe column names (`kappa2_x_yy`, `kappa1_x_yy`, `kappa0_x_yy`). JSON top level becomes `{"meta": {...}, "units": {...}, "rows": [...]}`, complex numbers as `{"re", "im"}`.

### 4.5 Python API mirroring the TOML [O][M]
```python
import qinetic as qk
inp = qk.load("afm_honeycomb.toml")            # validated, normalized Input object (dict-like)
inp = qk.Input.from_dict({...})                 # or build in a notebook
model = inp.model()                             # == config.model_from_config
res = qk.run(inp, tables=["bulk"], folder=None) # returns results objects; writes files only if folder is given
res.bulk.to_dataframe()                         # optional pandas
```
Requires splitting each runner in `cli/runners.py` into *compute* (returns records) and *export* (writes files); today they do both and read `cfg` directly. The current `config.load` / `model_from_config` stay as stable aliases.

---

## 5. Incremental plan (small, safe steps)

**Quick wins (each < 1 hour, no behaviour change for valid inputs)**
1. **H** Write `meta.json` + copy of the input + `run.log` in `cmd_run`/`cmd_bands`/`cmd_symmetry` using the existing `provenance.save` (`main.py:140`).
2. **H** Catch all exceptions in `main()` (`main.py:170-185`): `TOMLDecodeError` → `input error: <file>:line:col …`; `FileNotFoundError`; `ValueError/TypeError/KeyError` → `error: … (run with --traceback)`.
3. **H** `[units] temperature` must be "K" or "code", else `ConfigError` (`main.py:144`); add a `T_K` column to bulk CSVs when kelvin is used.
4. **M** `qkt run` with no calculation table → exit 2 plus "did you mean" over the table names (`main.py:157-159`).
5. **M** Don't `makedirs` for `check` (`main.py:174`); fix the collinear branch/label in `cmd_check` (`main.py:32-56`); fix the `#{where}` message (`config.py:266`); add `'exchange'` to the hint at `config.py:548`.
6. **M** `bands.csv` next to `bands.png` (`main.py:105`); axis label per model kind.
7. **L** Move the `[light]` README row back into its table; add `zeeman`, `tau1_magnetization`; delete "geometry, N" from `config.py:31`.
8. **L** `--version`; per-subcommand descriptions in `argparse`.

**Step A — unknown-key warnings (1–2 days).** Build the schema for the model tables first (`[model]`, `[lattice]`, `[[interaction]]`, `[anisotropy]`, `[field]`), then calculation tables. Phase 1: *warn* on unknown keys with suggestions; run all `examples/*.toml` and the test suite inputs to confirm zero warnings; phase 2 (next minor): make it an error, with `[output] strict = false` as escape hatch.

**Step B — validate everything up front.** `qkt check` runs the full schema validation (including `[bulk]`, `[light]`, `[[experiment]]`) and prints the run plan. Move the choice checks now in `engines/responses.py` into the schema.

**Step C — aliases and renames.** Introduce canonical names (`force_relaxation`, `heater_harmonics`, `relax_edges`, `tau_ps` everywhere in experiments) with old names as aliases + one-line deprecation notes; update examples in the same commit.

**Step D — unit strings.** Implement §4.3 for temperatures, `tau`, `B` (+ `g`), `omega`, lengths in experiments; plain numbers unchanged. Add tests: same physics from "10 K" and from the code-unit number.

**Step E — self-describing outputs.** Commented CSV headers, safe column names (keep old column names for one release behind `[output] legacy_columns = true`), JSON with `meta`/`units`/`rows`.

**Step F — `qkt init` and `qkt schema`**, templates generated from 4–6 curated examples; README key tables generated from the schema.

**Step G — Python API.** Split runners into compute/export; `qinetic.load`, `qinetic.run`; documented in README "Python use".

**Step H — packaging hygiene before the public release.** Single-source version, PEP 639 license, URLs/classifiers, warnings on flat aliases (or declare them public), CHANGELOG entry listing every alias and deprecation.

---

### Summary of priorities
- **H**: unknown keys silently ignored (wrong physics with exit 0); silent unit misinterpretation (`temperature = "kelvin"`; kelvin in log but code units in files; `[[experiment]]` T always kelvin, `tau_ps` vs `tau_s`); tracebacks for ordinary input errors; no provenance/input copy in run folders; units and per-cell/per-area conventions absent from output files.
- **M**: lazy validation of calculation tables; `qkt check` mis-describes collinear spin models and creates empty folders; no bands data file; README drift; duplicated version string; three meanings of "relax".
- **L**: naming/default inconsistencies across tables, figure labels, packaging metadata, flat-alias policy.
