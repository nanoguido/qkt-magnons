# Changelog

## 0.2.0 (2026-12-13)

* Force drive: `relaxation = "same"` (default; every order relaxes at `1/tau`, as the temperature gradient) or
  `"adiabatic"` (order `n` at `n/tau`, Varshney *et al.*). Version 0.1.0 used the adiabatic convention only, which
  halves the second-order Drude term of the force.
* `qktmag.analysis`: `kappa0` by sectors (`decompose`), second order at finite `tau` without expansion (`exact_tau`),
  currents in W/m (`[units]`, temperatures in kelvin), equilibrium magnetization profile of ribbons, plateau
  temperature profile (`profile = "plateau"`), net spin current through a cut of a flake.
* `examples/mnps3.toml`: `D2 = 0.01` meV and currents in W/m, as in the paper.
* Tests: gradient versus force with the same rate, Table III (sectors), finite `tau`, ribbon magnetization, MnPS3.
* Citation: G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Pure nonlinear transverse magnon heat current in a
  honeycomb antiferromagnet at zero field* (2026).

## 0.1.0 (2026-11-09)

* First release.
