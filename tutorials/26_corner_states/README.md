# 26 · Spin-polarized corner states

**Goal:** find the corner states of a finite flake and see which spin each carries.

**Physics.** The 2D antiferromagnetic Rice-Mele model of tutorial 24 has P = (½, ½) when |u| > |w|. On a finite
flake every corner then holds a bound state.
* The s-d exchange Δ splits each corner state by spin.
* A column potential V_d^x makes opposite corners inequivalent.

The result is eight corner states, one per corner and spin, each at its own energy. A probe tuned to one energy
excites one corner with one spin.

**Publication:** P. Vergara, G. Sáez, M. A. Castro, S. Allende and A. S. Núñez, Research Square preprint (2024),
doi:10.21203/rs.3.rs-3971057/v1, Figs. 4(g, h) and 6. Here u = 4, w = 2, Δ = 2, V_s = 1, V_d^x = 1.5 on a
7 × 7-cell (14 × 14 sites) flake.

## Run

```bash
qkt run tutorials/26_corner_states/input.toml     # -> results/tutorial_26
python tutorials/26_corner_states/check.py results/tutorial_26
```

## Input

```toml
[finite]
geometry = "flake"        # or "ribbon": bands of a strip, coloured by edge
Nx = 7
Ny = 7
charge = "sz"             # <S^z> of every state
corner_radius = 0.75
```

The log lists every corner state: energy, corner, weight and ⟨S^z⟩. `finite.json` holds the whole spectrum, the
corner and edge weights of every state, and the densities of the corner states. `finite.png` plots them.

![corner states](../../docs/images/tutorial_26_corner_states.png)

From Python: `geometries.finite.flake_spectrum(model, Nx, Ny, charge="sz")` and `ribbon_spectrum(model, Ny)`.
Both work for any Hermitian model: fermions, or magnons without pairing.

## Comparison (`check.py`)

| quantity | Qinetic | publication |
|---|---|---|
| corner states | 8: one per corner and spin, \|⟨S^z⟩\| = ½ | Fig. 6(e, g) |
| energies | all different, spacing ≥ 1 | "the corners can be excited separately" |
| E − on-site energy of the corner orbital | 4 × 10⁻⁴ (finite size) | exact corner state of the semi-infinite corner |
| V_d = 0 | each state shared by two opposite corners | Fig. 6(b, d) |
| trivial phase (u = 2, w = 4) | no corner states | P = (0, 0) |
