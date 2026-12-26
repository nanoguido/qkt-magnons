# 17 · Python API

**Goal:** use Qinetic from Python: load an input file, change a parameter in a loop, compute bands, Chern numbers
and κ_xy without the command line.

**Physics.** The model of tutorials 01 and 02. Here the DMI strength D is swept: κ_xy grows with D while the Chern
numbers stay ∓1.

**Publication:** S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016), Eqs. (9) and (12).

## Run

```bash
python tutorials/17_python_api/api.py       # D = 0.05, 0.1, 0.2: kappa_xy and Chern numbers
python tutorials/17_python_api/check.py     # the same against Eq. (12)
```

## What to look at (`api.py`)

```python
from qinetic import QKTGrid, responses, analysis
from qinetic.inputs import config

cfg = config.load("input.toml")            # checked; units converted; a plain dict
cfg["interaction"][2]["D"] = 0.2           # edit it
m = config.model_from_config(cfg)          # the model (Hamiltonian, metric, charges)
g = QKTGrid(m, N=60)                       # k grid: energies g.L, velocities, Berry connection
responses.linear(g, T, "heat", "gradient")["hall"]   # kappa_xy per cell
analysis.chern_numbers(g)                  # Chern number of every band
```

`responses.second_order(g, T, "heat", "gradient")` gives the second-order tensors κ^(n), and
`responses.light(g, omega, pol, T)` the DC photocurrents. The same functions are behind `qkt run`.

## Reference figure

`check.py` writes this figure to `docs/images/`; compare it with your own sweep.

![κ_xy(D) from the Python loop of `api.py` (points) against Owerre's Eq. (12) (dashed).](../../docs/images/tutorial_17_kappa_vs_D.png)

κ_xy(D) from the Python loop of `api.py` (points) against Owerre's Eq. (12) (dashed).

## Comparison with the publication (`check.py`)

| D | 0.05 | 0.1 | 0.2 |
|---|---|---|---|
| κ_xy at T = 1, Qinetic = Eq. (12) | 0.068971 | 0.10095 | 0.13700 |
| \|C\| | 1, 1 | 1, 1 | 1, 1 |

## Try next

* Sweep the field `cfg["field"]["Bz"]` and watch κ_xy fall as the gap opens.
* Use the result dicts with your own plotting or fitting code; nothing is written to disk unless you do it.
