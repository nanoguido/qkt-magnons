# 27 · Landauer transport through edge channels

**Goal:** compute two-terminal transport, T(E), the conductance and the heat conductance, and see why the edge
channel of a Chern insulator is robust to disorder.

**Physics.** We connect a ribbon to two clean semi-infinite leads. The transmission between them,
T(E) = Tr[Γ_L G Γ_R G†], counts the open channels.
* In the bulk gap of a Chern insulator one chiral channel runs along each edge, so T = |C| = 1.
* On the same edge there is no channel going the other way, so disorder cannot backscatter: T stays 1.
* In the bands, the same disorder cuts T by a factor of five.

From T(E) follow the conductance G = e²/h, the Seebeck coefficient and the heat conductance. Their ratio is the
Lorenz number π²/3 (Wiedemann–Franz).

**References:**
* Landauer, IBM J. Res. Dev. 1, 223 (1957); Büttiker, PRL 57, 1761 (1986)
* Caroli et al., J. Phys. C 4, 916 (1971)
* Halperin, PRB 25, 2185 (1982)

The model is the Haldane model of tutorial 18.

## Run

```bash
qkt run tutorials/27_landauer_edge_transport/input.toml     # -> results/tutorial_27
python tutorials/27_landauer_edge_transport/check.py results/tutorial_27
```

## Input

```toml
[transport]
Ny = 16                         # cells across the ribbon; transport along a1
Nx = 30                         # device length (principal layers)
energies = [-3.525, 3.475, 141] # E_min, E_max, points
disorder = 1.0                  # Anderson: on-site energies in [-W/2, W/2]
samples = 8
# charge = "sz"                 # T resolved by the spin arriving in the right lead
```

For every temperature in `[calculation]` the log gives G, S, κ, κ/κ₀ and the Lorenz number at μ, computed on a
fine grid of their own. It also works for magnons: tutorial 02's Chern magnon insulator has one edge magnon in its
gap. For bosons only κ is given; in a gapless band it tends to the quantum π²k_B²T/3h.

![transmission](../../docs/images/tutorial_27_transport.png)

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| clean T(E) | integers (within 10⁻⁵) | open channels |
| T in the gap, clean | 1 | \|C\| = 1 |
| T in the gap, W = 1 | 0.9998 | no backscattering |
| T in the bands, W = 1 | 0.22 × clean | backscattering |
| trivial phase (M = 0.7) | 0 | C = 0 |
| G at T = 0.005 | 0.9997 e²/h | one channel |
| Lorenz number | 3.2877 | π²/3 = 3.2899 |

**Note.** A ribbon of finite width has a dip at E = 0 (here E − μ = −0.15), where the channels of the two edges
cross and hybridize. The gap of that dip closes as e^{−W/ξ} with the width W.
