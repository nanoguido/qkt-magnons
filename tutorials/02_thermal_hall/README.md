# 02 · Thermal Hall effect

**Goal:** compute the thermal Hall conductivity κ_xy(T) of magnons and compare it with a closed formula.

**Physics.** A temperature gradient along x drives a magnon heat current along y when the bands carry Berry
curvature (tutorial 01). The transport coefficient includes the correction from the magnetization current
(Matsumoto and Murakami), which `qkt` removes by default (`transport = true`).

**Publication:** S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016), Eq. (12), Fig. 2 parameters.

## Run

```bash
qkt run tutorials/02_thermal_hall/input.toml -o results/tutorial_02      # about 2 s
python tutorials/02_thermal_hall/check.py
```

Output: `bulk.json`, `bulk_heat_gradient.csv` (columns explained in `meta.json`) and `bulk_heat.png`.

## What to look at

* `[bulk]`: the k grid `N`, the observable (`heat`), the drive (`gradient`) and the order (`1`: linear response).
* `linear_hall` in the CSV is κ_xy **per unit cell** (k_B = ħ = 1). Divide by the cell area, 3√3/2, for the per-area
  value of Eq. (12).
* κ_xy saturates at high T (Eq. 13 of the paper gives the limit).

## Comparison with the publication (`check.py`)

| T (units of J) | 0.2 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|
| κ_xy, Qinetic = Eq. (12) | 1.3256e-3 | 0.043871 | 0.10095 | 0.12852 | 0.13794 |

They agree to better than 1e-4 (relative). The sign is fixed by the product κ_xy·C₋ < 0, as in the paper. The
full comparison (30 temperatures, the high-T limit, the low-T law, sign maps) is in
`benchmarks/owerre2016_honeycomb_fm`.

## Try next

* Physical units: add `[units] energy_meV = 1.0` and write `temperatures = ["2 K", "5 K", "10 K"]`.
* `transport = false` in `[bulk]`: the local current without the magnetization correction. It is not the measured
  quantity: at h = 0 and low T it goes as T² instead of T⁴ (see the benchmark README).
* `orders = [1, 2]`: add the second-order response (tutorial 06).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_02_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_02_bulk_heat.png)
<!-- /figures -->
