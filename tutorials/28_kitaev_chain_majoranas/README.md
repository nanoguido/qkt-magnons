# 28 · Superconductors and Majorana zero modes

**Goal:** write a superconductor, find its Majorana zero modes and see them in a conductance measurement.

**Physics.** Add `[[pairing]]` bonds to a fermion model and it becomes a superconductor. Qinetic then uses the
Bogoliubov-de Gennes basis (c, c†). Its bands come in pairs ±E, and the negative half is filled.

The Kitaev chain (spinless fermions, p-wave pairing between neighbours) is topological for |μ| < 2t. Kitaev's
Pfaffian invariant is then M = −1, and:
* **in a finite chain** one Majorana sits at each end, at zero energy up to a splitting ∝ e^{−L/ξ};
* **in a junction** a normal lead attached to the wire sees perfect Andreev reflection at zero bias:
  G(0) = 2e²/h for any tunnel barrier. A trivial wire gives G(0) → 0.

`check.py` also verifies two more cases:
* an s-wave superconductor (Blonder–Tinkham–Klapwijk);
* the 2D chiral p-wave superconductor, whose thermal Hall conductance is half a quantum: one chiral Majorana edge.

**References:**
* Kitaev, Phys. Usp. 44, 131 (2001)
* Law, Lee and Ng, PRL 103, 237001 (2009)
* Blonder, Tinkham and Klapwijk, PRB 25, 4515 (1982)
* Read and Green, PRB 61, 10267 (2000)

## Run

```bash
qkt check tutorials/28_kitaev_chain_majoranas/input.toml   # Majorana number M = -1
qkt run   tutorials/28_kitaev_chain_majoranas/input.toml   # -> results/tutorial_28
python tutorials/28_kitaev_chain_majoranas/check.py results/tutorial_28
```

## Input

```toml
[[pairing]]                 # Delta c^dag_i c^dag_j(R) + h.c.  (s-wave: two orbitals, up and down, R = 0)
bonds = [[0, 0, 1, 0, 0.6]]

[finite]                    # a 30-site chain: the two Majoranas
Nx = 30
Ny = 1

[transport]                 # normal lead | barrier | superconductor
andreev = true
barrier = 1.0
# lead_mu = 1.0             # a different chemical potential for the normal lead
```

![Majoranas and Andreev conductance](../../docs/images/tutorial_28_majoranas.png)

From Python:
* `analysis.majorana_number(model)`
* `geometries.finite.majorana_modes(model, L)`
* `geometries.transport.andreev_conductance(model, Ny, E, barrier=U)`

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| bands | closed form within 10⁻¹⁵ | ±√((2t cos k + μ)² + 4Δ² sin² k) |
| M for μ = −2.5 … 3 | −1 exactly for \|μ\| < 2 | Kitaev |
| Majoranas, 30 sites | one per end (weights 1.0000 / 0.0000) | |
| splitting E₀(20)/E₀(10), μ = 0 | 9.7656 × 10⁻⁴ | ((t−Δ)/(t+Δ))⁵ |
| G(0), barrier 0, 1, 3 | 2, 2, 2 e²/h; peak narrows | Law, Lee, Ng |
| G(0), trivial wire | 2 × 10⁻¹⁰ | 0 |
| s-wave, transparent | 3.989 below, 2.016 above the gap | 2G_N = 4, G_N = 2 |
| p + ip: κ_xy / (π²k_B²T/3h) | −0.5 | −C/2 |
