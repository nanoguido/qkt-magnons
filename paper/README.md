# Data of the article

G. Sáez and R. E. Troncoso, *From Berry curvature to quantum metric: nonlinear magnon heat transport in
PT-symmetric antiferromagnets* (2026).

`figure_data/` holds the data drawn in every figure of the article and of its Supplemental Material (SM): one folder
per figure, one file per panel. The tables are printed in full in the article; `tests/test_paper.py` recomputes
Table III with this package (`pytest -k table3`).

| folder | figure | content |
|---|---|---|
| `fig1` | Fig. 1 | model: lattice drawing, magnon bands with strain and field, Berry curvature and quantum metric in the Brillouin zone |
| `fig2` | Fig. 2 | transport coefficients versus temperature: Hall, Drude, Berry-curvature dipole, intrinsic; by geometry and by origin |
| `fig3` | Fig. 3 | (a) intrinsic response of the strained antiferromagnet, (b) second-order heat current of monolayer MnPS3 for a gradient of 1 K/um (kelvin, meV) |
| `fig4` | Fig. 4 | ribbon: equilibrium magnetization, second-order current across the ribbon, Drude coefficient versus width, Drude and intrinsic coefficients versus temperature |
| `figS1` | Fig. S1 | magnetization correction at linear order: spin Nernst and thermal Hall coefficients |
| `figS2` | Fig. S2 | moment of the equilibrium boundary currents of the flake over the closed form, versus 1/N |
| `figS3` | Fig. S3 | equilibrium bond currents of a flake (N = 32): spin, energy, energy with a field |
| `figS4` | Fig. S4 | bulk, ribbon and flake: spin Nernst, thermal Hall, second-order heat response |
| `figS5` | Fig. S5 | schematic of the ribbon with a temperature difference (drawing, no data) |
| `figS6` | Fig. S6 | intrinsic and Drude coefficients, statistical drive versus Luttinger's force |
| `figS7` | Fig. S7 | thermal transport coefficients versus temperature, all methods |

## File format

Plain CSV with a header of `#` lines (figure, panel title, axis labels, units). Panel titles and axis labels are
copied from the figure and may contain LaTeX.

* `panelN.csv`: columns `kind, series, label, x, value, value2`. Each curve is one `series`, with the legend `label`
  when the figure has one. `kind` is
  * `line` or `points`: the curve `value(x)`;
  * `errorbar`: points with error `value2`;
  * `band`: a shaded range from `value` (lower) to `value2` (upper);
  * `scatter`: markers at `(x, value)`, with the color value in `value2` when there is one;
  * `reference_line`: a horizontal or vertical guide line.
* `panelN_map0.csv`: a quantity on a regular grid (rows are y, from below), with the `extent` in the header.
* `panelN_vectors0.csv`: arrows `x, y, u, v` (bond currents).

Units: hbar = k_B = 1, energies and temperatures in units of J1 unless the axis says otherwise; transport
coefficients per unit cell, with the conventions of the article (README of the package, "Conventions and units").

## Reproducing the calculations

All calculations of the article use the method implemented in this package. The input files in `examples/` set up the
same models: `afm_honeycomb.toml` (bulk), `afm_ribbon_light.toml` (ribbon and flake) and `mnps3.toml` (MnPS3).
