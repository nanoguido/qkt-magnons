# 04 — Release readiness and onboarding (audit before 0.6.0)

Scope: `tests/`, `benchmarks/`, `examples/`, `README.md`, `CHANGELOG.md`, `docs/`, `pyproject.toml`, `LICENSE`, CI,
and what a newcomer runs into. State audited: commit `ac44846` (rename to Qinetic), 2026-12-26.
**[F]** = verified fact (file:line or command output). **[O]** = opinion or recommendation.

---

## 0. Blockers found (read first)

1. **[F] `pytest` from the repository root fails at collection.** `pytest --collect-only -q` gives
   `212 tests collected, 16 errors`: the 17 files `benchmarks/*/quick_test.py` share one basename, pytest collects
   them (they match `*_test.py`), and every one after the first fails with "import file mismatch". There is no
   `testpaths` in `pyproject.toml:21-22`. CI runs exactly `pytest -q` (`.github/workflows/tests.yml:25`), and the
   README tells users to run `pytest` (`README.md:563-566`). Unless CI was last green before these files were added
   (the first `quick_test.py` is in `e9db6f9`, 2026-12-25), **CI is red on `main`**. I could not check this (no `gh`
   on this machine). Fix (one line): `testpaths = ["tests"]` under `[tool.pytest.ini_options]`. `pytest tests`
   collects 211 tests with no errors.
2. **[F] Install instructions point to a repository that does not exist yet.** `README.md:35` says
   `git clone https://github.com/nanoguido/qinetic.git`, but `git remote -v` shows `nanoguido/qkt-magnons`.
3. **[F] Provenance schema changed with the rename.** `analysis/provenance.py:35` now writes `qinetic_version`. All
   21 `benchmarks/*/results/meta.json` still have `qktmag_version` (written before the rename), so a report
   generator that reads one key will miss the other.
4. **[F] Benchmark status is recorded in three places that disagree** (details in §2): `registry.toml`,
   `REPORT.md` and `results/report.json`. One example is Owerre 2016: `REPORT.md` says "passes", `registry.toml`
   says "running", and `report.json` has `passed: false`.

---

## 1. Test suite

### 1.1 Organization [F]

- 23 files, 2600 lines. `pytest tests --collect-only` gives **211 tests**, 207 with `-m "not slow"`. (The
  brief's figure of 168 is out of date.)
- Largest files: `test_benchmarks.py` (27), `test_experiments_nonlocal_lsse.py` (22),
  `test_experiments_neutron_nv.py` (22), `test_noncollinear.py` (18), `test_lattices.py` (14).
- The `slow` marker is declared at `pyproject.toml:22` and used only 4 times, all in `tests/test_realspace.py:17,45,60,113`.
  Nothing deselects slow tests by default, and CI runs them.
- Fixtures: one session fixture, `afm_cfg` (`conftest.py:9`), plus a plain helper `afm_model` (`conftest.py:15`) that tests
  import with `from conftest import afm_model` (`test_paper.py:5`). This works only because of rootdir-based
  `sys.path` insertion. Six module fixtures are local (`test_analysis.py:12`, `test_benchmarks.py:22`,
  `test_experiments_photocurrent.py:35`, `test_force_relaxation.py:15`, `test_heater.py:75`, `test_literature.py:13`).
- Repeated setup: 35 places load a TOML file or build a model by hand. The `EX = os.path.join(HERE, "..", "examples")`
  pattern is repeated, and `test_symmetry.py:10,53,63` uses **cwd-relative** paths (`"examples/afm_honeycomb.toml"`), so
  that file fails when pytest is started from another directory.
- `test_benchmarks.py:73-84` runs every `benchmarks/<case>/quick_test.py` in a **subprocess** (a workaround for the
  basename clash). Each quick test file's docstring still says "to be merged into tests/test_benchmarks.py"
  (for example `benchmarks/owerre2016_honeycomb_fm/quick_test.py:1`).
- Speed spot checks: `test_lswt.py` + `test_model.py` + `test_strain.py` (12 tests) take 0.96 s. One
  `test_paper.py::test_table3[AFM]` (N = 150, second order) takes 1.3 s. Likely slow tests, judged from grid
  sizes and geometry: `test_realspace.py` (ribbons, already marked), `test_heater.py:68-79` (`RelaxedFlake` 14×16
  and 10×12, two domains), `test_analysis.py` (several N = 150 grids and ribbons), and the 17 benchmark subprocesses
  (each pays for interpreter start and imports). Run `pytest tests --durations=25` once on the cluster to get real numbers.

### 1.2 Coverage map: test imports → `src/qinetic` modules [F]

| module | tested by | notes |
|---|---|---|
| `models/spins/collinear` (via `lswt`) | test_lswt, test_lattices, test_paper, many | well covered |
| `models/spins/noncollinear` | test_noncollinear, test_exchange_quadratic | good |
| `models/lattice`, `layers`, `strain`, `phonons`, `quadratic`, `magnetoelastic` | own test files | good |
| `engines/kinetic`, `responses`, `diagonalize`, `statistics` | nearly all | good |
| `engines/optics` | test_benchmarks, test_experiments_photocurrent | covered through the light couplings |
| `engines/collisions` | 1 file (heater) | thin |
| `geometries/realspace`, `heater` | test_realspace (slow), test_heater, test_analysis | good |
| `symmetry/group`, `neumann` | test_symmetry | good |
| `analysis/tools`, `literature` | test_analysis, test_literature | good |
| `analysis/provenance` | **none** | the guarantee behind the "provenance" claim is untested |
| `experiments/*` (8 modules) | 5 test files + `test_experiments_toml` | good |
| `inputs/config` | indirectly everywhere; `ConfigError` paths only in test_exchange_quadratic | error messages mostly untested |
| `cli/main`, `cli/runners` | only `high_symmetry_points` (test_lattices) and CI's `qkt check`/`qkt bands` | **`qkt run` and `qkt symmetry` are never exercised** |
| `exporters/tables`, `exporters/figures`, `plotting` | **none** | output formats (JSON/CSV column names) can change silently |
| `qktmag` alias | **none** | deprecation shim untested |

- Tests import mostly through the **legacy flat names** (`from qinetic.engine import QKTGrid` 10×,
  `qinetic.lswt`, `qinetic.lattice`). **[O]** The refactor should move the tests to the new layout and keep one
  dedicated test for the aliases, so the aliases can be removed later without editing 15 files.
- Examples: 11 of the 21 `examples/*.toml` are never loaded by a test (`afm_bilayer_sliding`, `afm_honeycomb_field`,
  `afm_honeycomb_heater`, `afm_honeycomb_strain`, `afm_ribbon_light`, `bosons_quadratic`, `kagome_afm_breathing`,
  `kagome_afm_jarosite`, `kagome_fm`, `kitaev_honeycomb`, `square_afm`). An example that stops parsing would go unnoticed.

### 1.3 Regression baseline of numbers

- **[F] Yes, for the paper.** `test_paper.py:10-35` checks Table IV to the last printed digit, and requires
  symmetry-forbidden entries to be < 5e-8. The benchmark quick tests check closed formulas to 1e-10.
- **[F] No baseline for the examples and the CLI outputs.** No stored `bulk.json` or CSV values; the
  `examples/results/` and top-level `results/` folders are git-ignored (`.gitignore:3`).
- **[O]** Add `tests/regression/` with one small JSON per example (a few coefficients at a coarse N, stored with
  `rtol`), regenerated by a `--update-baseline` flag. This catches unintended numerical changes during the refactor,
  which the closed-form tests do not cover (for example ribbons, heater, experiments chains).

---

## 2. Benchmarks

### 2.1 Uniformity [F]

21 case folders, plus `cluster/`, `report/`, `common.py`, `registry.toml` (23 entries), `references.bib`.

| item | uniform? | exceptions |
|---|---|---|
| `README.md`, `model.toml`, `run.py`, `compare.py` | yes (21/21) | — |
| `reference.py` | 20/21 | `go2019_magnon_polarons` has none |
| `quick_test.py` | 17/21 | none in `cheng2016`, `go2019`, `neumann2022`, `zyuzin2016` (the Cheng and Zyuzin checks are inline in `tests/test_benchmarks.py:22-55`) |
| `common.save` / `common.report` | yes (all `run.py`/`compare.py`) | — |
| `results/{data.npz, meta.json, report.json}` | yes (21/21) | — |
| figure | names differ (`owerre2016.png`, `cheng2016_map.png`, `go2019_fig1b.png`, `lockin_2omega.pdf`, …) | PDF only: `hirata2025`, `zhang2021`; **no figure**: `vaidya2020` |
| `meta.json` code state | 4 commits (`7afa8f2`, `e83133d`, `51f973d`, `405220c`) | `git_dirty: true` for `cornelissen2016_spin_seebeck`, `fujiwara2023`, `go2019` (run on a laptop), `neumann2022` |
| `report.json` passed | 17 true | **false**: `owerre2016` (T⁴ asymptote), `neumann2022` (B2t vs Table I), `wang2024` (δ of max, N convergence), `chern2021` |

Inconsistencies between the three status sources:
- `REPORT.md` (dated 2026-12-25) covers 9 cases. The 12 newer cases (experiments, light, neutrons, NV) appear only in
  the registry and `README.md:604-610`.
- `REPORT.md` still lists the τ¹ magnetization term as "pending (a physics decision)". `CHANGELOG.md:34` says it is
  now the transport coefficient.
- `registry.toml` statuses are free text ("agrees (structure, Chern, …); kappa_lim 4-6 % off …"), so they cannot be
  aggregated by a program. Two entries have no folder: `kuwabara2026_nonlinear_hall` points to `../examples/reproductions`,
  and `field_gradient_drift` is "planned".

### 2.2 From folders to an automatic verification report [O]

The building blocks are already there: `common.report` writes structured checks, and `provenance` records the code state.
What is missing is one source of truth plus one generator.

1. **Registry as metadata, report.json as verdict.** In `registry.toml` keep only static fields: `id`, `bibkey`, `doi`,
   `observable`, `engine`, `tier` (exact / converged / experiment), `figure`, `known_differences` (short text),
   and a controlled `expected` value (`pass` | `known-difference` | `open`). Drop the free-text `status`. The
   verdict comes from `results/report.json`; a case is green when `passed == (expected == "pass")`.
2. **Uniform result contract** checked by a test (`tests/test_benchmark_layout.py`): every case has the five files,
   `results/figure.png` (a fixed name, plus a PDF), and a `meta.json` with `qinetic_version`, a commit, and `git_dirty == false`.
   Accept the old key `qktmag_version` for one release, then re-run.
3. **`benchmarks/make_report.py`** (also `qkt verify --report`) writes `docs/verification/index.md`, with one row per
   case (paper, observable, number of checks passed, worst deviation, commit, date, badge) and one page per case
   (README text, check table from report.json, figure, the conventions table, the meta.json fields). It replaces the
   hand-written `REPORT.md` and `docs/gallery.md`; their prose about differences moves into each case README.
4. **Two tiers in CI**: quick checks on every push (seconds), and the converged runs on the cluster before each
   release. The release tag records the commit of the converged results; the report shows a "stale" flag when a
   result's commit is older than the last change to `src/qinetic/engines/`.
5. **Optional**: a JSON summary at `docs/verification/summary.json` and a shields.io endpoint badge
   ("verified: 17/21 · 4 known differences") in the README.

---

## 3. Documentation for a newcomer

### 3.1 Current state [F]

- Everything lives in one 677-line `README.md`: install, quick start, a 300-line TOML walk-through (`README.md:51-407`),
  symmetry, conventions (`:437`), Python use (`:496`), layout, tests, examples, benchmarks, experiments, citation.
- The README is out of date in places. It says "New in 0.4.0" (`README.md:24`), but the version is 0.5.0 going on 0.6.0.
  The headline still reads "magnon … in collinear and non-collinear magnets" (`:10`, and in `src/qinetic/__init__.py:1`),
  while the package covers phonons and quadratic bosons. The `pyproject.toml:8` description differs again. The code
  layout block (`:532-552`) omits `experiments/`. "How to cite" (`:670`) names only the physics article, not the
  software.
- `docs/` holds `gallery.md` (178 lines), `experiments_roadmap.md` (23), `concept_map.{py,png,pdf}`, the logo, and
  `docs/blender/` (38 MB on disk, Spanish file names: `compuesta_*`, `curvas.py`, `etiquetas.py`). 23.5 MB of
  `docs/` is tracked, about half of the 45 MB tracked repository.
- No TOML reference that lists every key with type, default and units: keys are validated in code
  (`inputs/config.py`, 619 lines), and unknown keys are rejected only in `[layers]` (`config.py:309`).
- API docstrings: 301 of 371 public functions and classes have one. **0** functions have type annotations.
- CLI: `qkt {check,bands,run,symmetry} input [-o]` (`cli/main.py:165-168`). It has no `--version` and no
  `qkt init` or `qkt example` to fetch a starter file, and examples are not shipped in the wheel.

### 3.2 "First result in 5 minutes" path [O]

Today a newcomer must clone the repository, because the examples are not in the wheel. Target:
```
pip install qinetic
qkt example afm_honeycomb > afm.toml     # or: qkt init --template afm_honeycomb
qkt check afm.toml && qkt bands afm.toml && qkt run afm.toml
```
Ship 3–5 starter TOMLs as package data (`qinetic/examples/`). Print a one-screen summary at the end of
`qkt run` (files written, key numbers, a pointer to the docs page for each output).

### 3.3 Toolchain [O]

**MkDocs Material + mkdocstrings[python] (numpy-style docstrings) + mkdocs-jupyter** (executed tutorials), published to
GitHub Pages or Read the Docs. Markdown fits the existing prose; mkdocstrings reads the docstrings that already exist.
Sphinx would also work, but it adds reST friction for little gain here. Generate the TOML reference from a
single schema (a dict or dataclasses in `inputs/`) that the validator also uses, so the docs and the code cannot drift.

### 3.4 Page outline [O]

```
Home                      tagline, one figure, three entry buttons (theorist / experimentalist / developer)
Getting started
  Install                 pip, conda-forge later, from source
  First result in 5 min   the three commands above, with the expected figure
  Concepts                quasiparticle -> QuadraticModel -> QKTGrid -> response; concept map
Tutorials — theorists     bands & Berry curvature; linear Hall/Nernst; second order & tau orders;
                          symmetry analysis (Neumann); ribbons/flakes; non-collinear; phonons; hybrids; light
Tutorials — experimentalists  from meV/Å input to W/m; virtual experiments (lock-in 2ω, nonlocal Pt, LSSE,
                          edge accumulation, NV, neutrons, THz); "which coefficient does my set-up measure?"
Theory & conventions      Hamiltonian conventions (J>0 AFM, each bond once, DMI ν_ij), units ħ=k_B=1,
                          per-cell vs per-area, spin counting, transport vs local currents, tau expansion,
                          sign conventions vs literature (move REPORT.md's conventions table here)
Reference
  Input file (TOML)       one section per table, every key: type, default, units, example (auto-generated)
  Command line            qkt check|bands|run|symmetry, outputs and file formats (JSON/CSV columns)
  Python API              mkdocstrings pages per subpackage
Verification              auto-generated report (§2.2), one page per paper
Gallery                   generated from the verification and examples outputs
Developer guide           layout & dependency rule, adding a model/engine/experiment/benchmark, tests, release
Changelog · Citing · License
```

---

## 4. Release checklist

| item | status | evidence / action |
|---|---|---|
| License file | ✅ MIT | `LICENSE` (Sáez, Troncoso). [O] use PEP 639 `license = "MIT"` + `license-files` instead of `{text = "MIT"}` (`pyproject.toml:11`) |
| Version single-sourced | ❌ | `pyproject.toml:3` and `src/qinetic/__init__.py:22` both say 0.5.0. Use `dynamic = ["version"]` with `setuptools-scm` (tags `v0.2.0`…`v0.5.0` exist) or `attr: qinetic.__version__` |
| Classifiers, keywords | ❌ | none in `pyproject.toml` |
| `[project.urls]` (Homepage, Docs, Source, Issues, Changelog) | ❌ | none |
| Authors' ORCIDs/affiliations | ❌ | only in CITATION/codemeta |
| Optional deps (`docs`, `dev`) | partial | only `test = ["pytest>=7"]` |
| Examples as package data | ❌ | see §3.2 |
| `CITATION.cff` | ❌ | missing; GitHub "Cite this repository" and Zenodo read it |
| `codemeta.json` | ❌ | missing (JOSS and SciPost Codebases like it; generate it from CITATION.cff with `cffconvert`) |
| `.zenodo.json` / Zenodo GitHub integration | ❌ | missing; enable before tagging 0.6.0 so that the tag mints the DOI |
| CHANGELOG | ✅ | `CHANGELOG.md`, versions 0.1.0–0.5.0 and "Unreleased (0.6.0)". [O] adopt Keep-a-Changelog headings (Added/Changed/Deprecated/Fixed); add the rename as **Changed** and the `qktmag` alias as **Deprecated**, with a removal version |
| Git tags | ✅ | `v0.2.0`…`v0.5.0` |
| CI | partial | one workflow, Ubuntu, Python 3.9 and 3.12 (`tests.yml:14`), install + `pytest -q` + 2 CLI calls. Missing: macOS, 3.10/3.11/3.13, fast/slow split, build check (`python -m build`, `twine check`), docs build, cache |
| Fast vs slow | partial | marker exists, used 4×. Default `addopts = "-m 'not slow'"`; nightly/cluster job with `-m slow` |
| Python floor | [O] | 3.9 is end-of-life (Oct 2025). Raise to ≥ 3.10 for 0.6.0 |
| pre-commit, linting (ruff), formatting | ❌ | no config files |
| Typing | ❌ | 0 annotations; no `py.typed`. [O] annotate the public API (`QuadraticModel`, `QKTGrid`, `responses.*`, `config.*`) first; mypy in non-strict mode |
| Coverage measurement | ❌ | add `pytest-cov` in CI, upload as an artifact (no badge needed) |
| Contributing / code of conduct / issue templates | ❌ | `CONTRIBUTING.md` (incl. "add a benchmark" recipe), `CODE_OF_CONDUCT.md`, issue template "my result differs from paper X" |
| PyPI name | to check | verify that `qinetic` is free on PyPI and test with TestPyPI |
| Repository name | ❌ | rename `qkt-magnons` → `qinetic` on GitHub (redirects keep old links) |
| Repo hygiene | partial | `src/qinetic.egg-info/` is in the tree (ignored by `.gitignore:4`); `.DS_Store` files in the working tree; 23 MB of docs images and Blender sources are tracked. [O] move Blender/figure-production scripts to `tools/figures/` with English names, or to a separate repo; keep only final PNGs |
| Copyright of paper material | ✅ | `benchmarks/report/.gitignore` keeps `papers/`, `figs/` (publisher figures) and the compiled report PDF out of git. Keep it that way, and add a check to the release checklist |
| JOSS paper | ❌ | `paper/` holds the physics article data, not a `paper.md`. JOSS needs `paper.md` + `paper.bib` (reuse `benchmarks/references.bib`) |

---

## 5. Prioritized plan

### High — before tagging 0.6.0 (quick wins, under a day)

1. `testpaths = ["tests"]`, `addopts = "-m 'not slow'"` in `pyproject.toml`. Make the `test_symmetry.py` paths
   absolute. Confirm that CI is green.
2. Fix the README install URL. Rename the GitHub repository to `qinetic`. Update the "New in", the headline and
   the layout block. Add a short **software** citation next to the physics article.
3. Single-source the version (`setuptools-scm` or `attr:`). Add classifiers, keywords and `[project.urls]`. Add a
   `qkt --version` flag.
4. Add `CITATION.cff` (with ORCIDs), connect Zenodo, add `.zenodo.json`; tag `v0.6.0` → DOI → badge in the README.
5. Make provenance read both version keys, or re-run and re-save `meta.json` under the new name. Re-run the 4 dirty cases from
   a clean commit.
6. Reconcile the benchmark status: one `expected` field in the registry, the verdict from `report.json`. Update or
   retire `REPORT.md` (τ¹ is no longer pending).
7. Smoke test: parametrize over `examples/*.toml` and run `config.load` + `model_from_config` + `qkt check`
   (seconds; covers the 11 untested examples). Add a `qkt run` test on a tiny grid into `tmp_path` that also checks
   the output file names (covers `cli/runners`, `exporters`).

### Medium — 0.6.x (one to two weeks)

8. Docs site: MkDocs Material + mkdocstrings. First pages: Getting started, Theory & conventions (move it from the
   README and REPORT.md), CLI reference, API reference. Make the README short (pitch, install, 3 commands, links).
9. TOML schema in one place, used by the validator and by the generated reference. Reject unknown keys in
   every table, with "did you mean" hints.
10. `benchmarks/make_report.py` → `docs/verification/` (§2.2). Uniform figure names. Layout test. Rename each
    `quick_test.py` to `test_<case>.py`, or collect them with a `conftest.py` hook, to drop the subprocess workaround.
11. Regression baseline JSONs for the examples (§1.3). Tests through the new module paths, plus one alias test.
    A test for `analysis/provenance`.
12. CI matrix: Ubuntu + macOS × 3.10–3.13. Separate jobs for build + `twine check`, docs build and coverage.
    pre-commit with ruff (lint + format) and basic hooks. Publish to PyPI with trusted publishing on tag.
13. Two tutorials: theorist (Berry curvature → Hall → second order with symmetry) and experimentalist (MnPS3 in meV
    → W/m → 2ω lock-in signal), as executed notebooks.

### Low — before the software paper

14. Type annotations for the public API, `py.typed`, and mypy in CI.
15. `codemeta.json`, `paper.md`/`paper.bib` (JOSS) or a SciPost Codebases manuscript. Use the verification report
    as the central figure and table.
16. `CONTRIBUTING.md` with a step-by-step guide to adding a benchmark, issue templates, and a code of conduct.
17. Move the Blender/figure tooling out of `docs/`, slim the tracked images, and consider Git LFS or a separate assets repo.
18. Ship examples as package data with `qkt example <name>`; later a conda-forge recipe.
19. Nightly cluster run of the converged benchmarks, with a "stale result" detector (§2.2, point 4).

---

### Commands used (all a few seconds)
`pytest --collect-only -q` (root: 212 collected / 16 errors; `tests`: 211; `-m "not slow"`: 207);
`pytest tests/test_lswt.py tests/test_model.py tests/test_strain.py --durations=3` (12 passed, 0.96 s);
`pytest "tests/test_paper.py::test_table3[AFM]"` (1 passed, 1.30 s); file listings, `git ls-files`, `git tag`,
and parsing of `benchmarks/*/results/{meta,report}.json`.
