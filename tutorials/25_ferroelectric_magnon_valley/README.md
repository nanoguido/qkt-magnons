# 25 · Ferroelectric switching of magnon valleys

**Goal:** see how a ferroelectric polarization controls magnon valleys in a 2D multiferroic without spin-orbit
coupling: a valley Hall effect, an orbital Hall effect, and a nonlinear Hall effect under strain.

**Physics.** In monolayer Ti₂F₃ the Ti spins form a ferromagnetic honeycomb. The two sublattices sit in different
F cages (tetrahedral and octahedral), so their second-neighbour couplings differ: J21 ≠ J22. This breaks
inversion, not time reversal.
* The magnons get a gap 9S|J21 − J22| at K, with opposite Berry curvature at K and K′.
* There is no thermal Hall effect, but there is a valley Hall effect κ_v and an orbital Hall effect κ_o.
* Uniaxial strain breaks C₃ and turns on a Berry-curvature-dipole (τ¹) nonlinear Hall effect.

Switching the polarization swaps J21 ↔ J22. That reverses κ_v and the nonlinear Hall effect but leaves κ_o
unchanged.

**Publication:** Q. Du, J. Lu, X. Wan, Z. Zhang and Z. Jiang, Appl. Phys. Lett. **128**, 152901 (2026).
Table I: J1 = −30, J21 = −10, J22 = −5 meV.

## Run

```bash
qkt run tutorials/25_ferroelectric_magnon_valley/input.toml     # -> results/tutorial_25
python tutorials/25_ferroelectric_magnon_valley/check.py results/tutorial_25
```

## Input

Sublattice-dependent second neighbours: two `[[interaction]]` tables on `shell = 2`, one with `sites = [0]` and one
with `sites = [1]`. For FE-dn, swap their `J`. For the nonlinear Hall effect, add uniaxial strain:

```toml
[strain]
uniaxial = 0.03      # 3%, compressive: negative
angle = 90           # along y
```

and set `strain_exponent` on J1, i.e. how the exchange follows the bond length (the paper does not give it; 3 here).

From Python:

```python
K = (2 * model.lattice.b1 + model.lattice.b2) / 3
AN.valley_hall(g, T, K)                  # {'valley': kappa_v, 'total': kappa_xy}
AN.valley_hall(g, T, K, orbital=True)    # {'total': kappa_o, ...}  (orbital Hall)
```

## Reference figure

`check.py` writes this figure (also into your results folder), so you can compare it with your own run.

![Valley and orbital Hall coefficients against temperature for both ferroelectric polarizations (Fig. 3c, f), and the strain-induced Berry-dipole Hall coefficient at k_BT = 0.75|J₁| (Fig. 4d).](../../docs/images/tutorial_25_valley_switching.png)

Valley and orbital Hall coefficients against temperature for both ferroelectric polarizations (Fig. 3c, f), and the strain-induced Berry-dipole Hall coefficient at k_BT = 0.75|J₁| (Fig. 4d).

## Comparison (`check.py`)

| quantity | Qinetic | check |
|---|---|---|
| gap at K | 45 meV | text: "about 45 meV" |
| κ_xy | 0 | time reversal |
| κ_v (T/J1 = 0.5) | 0.0597 | Eq. (2) and the Kubo curvature, written in check.py |
| κ_v, FE-dn | −κ_v | Fig. 3(c) |
| κ_o | unchanged by switching | Fig. 3(f) |
| κ⁽¹⁾_{y;xx} | 0 without strain; sign set by FE state and by tension vs compression; linear in strain | Fig. 4 |

**Sign of κ_v.** Eq. (2) of the paper is written with γ_k = Σ e^{−ik·δ}. With the usual Fourier convention, which
Qinetic uses, the A–B element is Σ e^{+ik·δ}. The two differ by k → −k, which exchanges the labels K and K′. In
the paper's convention FE-up gives κ_v < 0, as in its Fig. 3(c); in ours it gives +0.0597. `check.py` verifies both.
