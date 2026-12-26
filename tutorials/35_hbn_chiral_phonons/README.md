# 35 · Chiral phonons of hexagonal boron nitride

**Goal:** find the circularly polarized phonons of hBN at the K and K′ valleys, their angular momentum and their
pseudo angular momentum, and check that time reversal makes the total angular momentum vanish.

**Physics.** In-plane phonons of a honeycomb lattice with two different atoms (B on site A, N on site B):
* each phonon carries an angular momentum **l_n(k) = ε†S^zε** (units of ħ; Zhang and Niu 2014). Time reversal
  gives l_n(−k) = −l_n(k), so the equilibrium total **J = Σ l_n (n_B + ½) = 0**;
* at **K** and **K′** the C₃ symmetry makes the modes circularly polarized (Zhang and Niu 2015). With different
  masses, one mode moves only N (l = −1 at K) and one only B (l = +1). In the other two, both atoms rotate in opposite
  senses (|l| < 1). **All signs flip at K′** (valley contrast);
* the **pseudo angular momentum** l_ph is the C₃ eigenvalue, C₃u = e^{−i2πl_ph/3}u. It combines the spin part
  (circular polarization: +1 for counter-clockwise motion) and the orbital part (the Bloch phase, which depends on
  the rotation centre). About the hexagon centre it is 0, 1, −1, 0 at K and 0, −1, 1, 0 at K′ (bands 1–4). About an atom it shifts by ∓τ (mod 3);
* a Raman (spin-phonon) term h L^z breaks time reversal: J ≠ 0, odd in h (tutorial 21).

The force constants are illustrative, in units of the nearest-neighbour longitudinal spring k_L1. The ratio
k_T/k_L = 0.25 is the one of Zhang and Niu's Fig. 1, and next-nearest neighbours are added. The masses are the
atomic masses of B and N in amu. `check.py` also runs Zhang and Niu's own model (m_A = 1, m_B = 1.2, K_L = 1,
K_T = 0.25).

**References:**
* L. Zhang and Q. Niu, PRL **112**, 085503 (2014) (angular momentum of phonons)
* L. Zhang and Q. Niu, PRL **115**, 115502 (2015) (valley-contrasting chiral phonons, pseudo angular momentum; Fig. 1)
* H. Zhu *et al.*, Science **359**, 579 (2018) (observation of chiral phonons in WSe₂)

## Run

```bash
qkt check tutorials/35_hbn_chiral_phonons/input.toml
qkt bands tutorials/35_hbn_chiral_phonons/input.toml -o results/tutorial_35
python tutorials/35_hbn_chiral_phonons/check.py results/tutorial_35      # ~2 s
```

## Input

```toml
[lattice]
type = "honeycomb"           # site A = boron at (0, 0), site B = nitrogen at (0, -1)

[phonons]
masses = [10.811, 14.007]    # amu
directions = "xy"            # in-plane modes (check.py adds the flexural ones with "xyz")

[[force]]                    # nearest neighbours B-N
shell = 1
longitudinal = 1.0
transverse = 0.25

[[force]]                    # next-nearest neighbours B-B, N-N
shell = 2
longitudinal = 0.1
transverse = 0.02
```

From Python:

```python
from qinetic import QKTGrid, analysis as AN
g = QKTGrid(model, N=36, shift=0.5)          # shift 1/2: symmetric under k -> -k, avoids Gamma
r = AN.phonon_angular_momentum(g, T=0.3)     # r["l"] per band and k; r["J"] = J_thermal + J_zero_point
```

The pseudo angular momentum is computed in `check.py` (function `pseudo`). The rotation acts as
(C₃u)(r) = R₃ u(c + R₃⁻¹(r − c)) on the displacement field u_α(R) = ε_α e^{ik·(R + r_α)}. K = (4π/3a, 0), and the
centre c is the hexagon centre (√3/2, −1/2), Zhang and Niu's choice.

![hBN phonons from K′ to K coloured by l_n(k) (blue +1, orange −1; values at K marked), and the equilibrium angular momentum J(h) with a Raman term](../../docs/images/tutorial_35_chiral_phonons.png)

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| Zhang–Niu model: frequencies at K, package vs dynamical matrix | 0.8246, 1.2500, 1.3693, 1.6606 (dev. 2·10⁻¹⁵) | independent D(k) |
| Zhang–Niu model: (s_A, s_B) of bands 2, 3 at K | (0, −1), (1, 0) | (0, −1), (1, 0) (Fig. 1) |
| Zhang–Niu model: bands 1, 4 at K | (−0.425, +0.575), (−0.575, +0.425) | A left, B right, \|s\| < 1 |
| Zhang–Niu model: l_ph, bands 1–4, K / K′ | 0, 1, −1, 0 / 0, −1, 1, 0 | Fig. 1(c) |
| hBN: l_n(K′) + l_n(K) | 0 | 0 (time reversal) |
| hBN: l of the N-only and B-only modes at K | −1, +1 (exact to 10⁻¹⁰) | ∓1 |
| hBN: l of the mixed modes at K | +0.2685, −0.2685 | \|l\| < 1 |
| hBN: l_ph about hexagon / B / N at K | [0, 1, −1, 0] / [−1, 0, 1, −1] / [1, −1, 0, 1] | Fig. 1(c); shift ∓τ |
| `phonon_angular_momentum` vs explicit formula | identical | |
| l_n(−k) + l_n(k) on the grid | 3·10⁻¹³ | 0 |
| J / Σ\|l\|(n_B + ½), T = 0.1, 0.3 | 4·10⁻¹⁷, 1·10⁻¹⁶ | 0 |
| Raman h = ±0.02, T = 0.3: J | ∓0.529; J(−h)/J(h) = −1 | ≠ 0, odd in h |
| xyz: flexural modes at K, l | 2·10⁻³² | 0 (no L^z) |
