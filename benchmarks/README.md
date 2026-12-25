# Benchmarks: published magnon responses reproduced with qkt-magnons

Each folder reproduces one published result. Each case contains:

| file | content |
|---|---|
| `README.md` | what is compared, the parameters and how each was fixed, conventions, outcome |
| `*.toml` | the model in the input format of the package |
| `reference.py` | the reference: closed formulas of the paper, or values read from its figures (with figure and method) |
| `run.py` | the calculation; writes `results/` with the data and `meta.json` (code version, commit, machine, inputs) |
| `compare.py` | figure and acceptance checks; writes `results/report.json` |

The cases are listed in `registry.toml`, and their references are in `references.bib`.

**Fixing the parameters.** A parameter is set from the paper's own equations, never by fitting. If the paper is
ambiguous (a convention, a factor of 2, a sign), the case README states the reading taken and, where it matters,
runs the alternatives.

**Signs.** A sign that depends on an unstated convention (e.g. the orientation of the DMI) is not a test. A
case compares only quantities that do not depend on such conventions (zeros, extrema, ratios, power laws), or fixes
the convention first from a closed formula of the paper.

**Running.** Quick checks are part of the test suite: `pytest tests/test_benchmarks.py` runs every `quick_test.py`, each in
its own interpreter. The converged runs go to
a cluster:

    sbatch --array=0-1%4 benchmarks/cluster/bench.sbatch cheng2016_spin_nernst zyuzin2016_spin_nernst

then `python benchmarks/<case>/compare.py`.
