# 32 · Hall bars: multi-terminal Landauer–Büttiker transport

**Goal:** measure R_xx and R_xy the way an experiment does — a finite sample, six contacts, current through two of
them, voltages on the others — and see the quantum Hall effect come out of edge channels.

**Physics.** A device of Nx × Ny cells is cut from the Bloch table, and semi-infinite leads of the same material are
attached to its edges (left, right, two on the bottom, two on the top). From the full Green function of the device
with all lead self-energies we get the transmission matrix T_pq(E) = Tr[Γ_p G Γ_q G†]. The Büttiker formula
I_p = (e²/h) Σ_q (T_qp V_p − T_pq V_q), with the current fixed and the floating probes free, gives every
four-terminal resistance.
* Chern insulator, μ in the gap: one chiral channel per edge. T is a cyclic permutation, T_{p,p+1} = |C|, so
  R_xx = 0 and |R_xy| = h/(|C|e²) (Büttiker 1988). Disorder cannot change this, since no channel runs backwards.
* Square lattice in a magnetic field (Hofstadter, flux 1/5 per plaquette): plateaus |R_xy| = h/(|t_r| e²) in every gap,
  with t_r from the TKNN Diophantine equation r = 5s_r + t_r. Above the band centre they are hole-like (t_r < 0).
* No field: R_xy = 0 by mirror symmetry, and T_pq = T_qp. Reversing the field gives T_pq(B) = T_qp(−B)
  (Onsager–Büttiker), even with disorder.
* Heat: the same matrix gives the thermal Hall bar. Each chiral channel carries κ₀ = π²k_B²T/3h.

**References:**
* M. Büttiker, PRL 57, 1761 (1986); PRB 38, 9375 (1988); IBM J. Res. Dev. 32, 317 (1988)
* X.-L. Qi, Y.-S. Wu and S.-C. Zhang, PRB 74, 085308 (2006)
* D. J. Thouless, M. Kohmoto, M. P. Nightingale and M. den Nijs, PRL 49, 405 (1982); D. R. Hofstadter, PRB 14,
  2239 (1976)
* D. S. Fisher and P. A. Lee, PRB 23, 6851 (1981); C. L. Kane and M. P. A. Fisher, PRB 55, 15832 (1997)

## Run

```bash
qkt check tutorials/32_hall_bar_multiterminal/input.toml
qkt bands tutorials/32_hall_bar_multiterminal/input.toml -o results/tutorial_32
python tutorials/32_hall_bar_multiterminal/check.py results/tutorial_32     # ~20 s
```

## Input

`input.toml` holds the Qi–Wu–Zhang model (m = −1, μ = 0.2 in the gap). The Hall bar is built in Python:

```python
from qinetic.geometries import multiterminal as MT
leads = MT.hall_bar_leads(30, 12, width=8)          # L, B1, B2, R, T2, T1 (counterclockwise)
bar = MT.MultiTerminal(model, 30, 12, leads, disorder=0.0)
res = bar.transmission([0.0])                       # T[i, p, q]: from lead q into lead p; R_pp on the diagonal
MT.hall_bar_resistances(res["T"][0])                # Rxx, Rxy, R2t, Rnl  (units h/e^2)
MT.resistance(MT.conductance_matrix(res["T"][0]), source, drain, plus, minus)
```

A lead is `dict(edge="left"|"right"|"bottom"|"top", start=..., width=...)`. Side leads are ribbons along a2, so any
lattice works. For a sheared cell (honeycomb) the device is a parallelogram and the side leads are tilted. Side
leads must stay one hopping range away from the corners and from each other.

## Reference figure

`check.py` writes this figure (also into your results folder), so you can compare it with your own run.

![Left: six-terminal transmission of the QWZ Hall bar in the gap, one chiral channel from lead p to p+1. Right: Hofstadter Hall bar at flux 1/5, R_xy on the TKNN plateaus and R_xx = 0 in every gap.](../../docs/images/tutorial_32_hall_bar.png)

Left: six-terminal transmission of the QWZ Hall bar in the gap, one chiral channel from lead p to p+1. Right: Hofstadter Hall bar at flux 1/5, R_xy on the TKNN plateaus and R_xx = 0 in every gap.

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| sum rules Σ_q T_pq = Σ_q T_qp = N_p | 3 × 10⁻⁹ | 0 (unitarity) |
| QWZ: channels per lead | 1 | \|C\| = 1 |
| QWZ: max \|T − chiral permutation\| | 4 × 10⁻⁶ | 0 |
| QWZ: R_xx, R_xy, R_2t (h/e²) | 5 × 10⁻¹⁰, −1, 1 | 0, −1/C, 1/\|C\| |
| QWZ: all 4-terminal R vs ideal chiral edges | 1.3 × 10⁻⁶ | 0 (Büttiker 1988) |
| QWZ, W = 2, 3 samples: R_xx, R_xy + 1 | 1.4 × 10⁻⁷, 1.3 × 10⁻⁹ | 0, 0 |
| QWZ, H → H*: R_xy | +1 | +1 |
| metal, disorder: T_pq(H) − T_qp(H*) | 1.2 × 10⁻¹² | 0 (Onsager–Büttiker) |
| thermal R_xy (1/κ₀), K/κ₀ − G | −1, 1.1 × 10⁻⁶ | −1/C, 0 |
| Hofstadter 1/5, gaps 1–4: R_xy | −1, −1/2, +1/2, +1 | −1/t_r, t_r = 1, 2, −2, −1 |
| Hofstadter: R_xx (all gaps) | ≤ 6 × 10⁻⁷ | 0 |
| Hofstadter, flux reversed: R_xy | +1, +1/2, −1/2, −1 | +1/t_r |
| square metal, B = 0: R_xy; T − Tᵀ with W = 2 | 2 × 10⁻¹⁴; 3 × 10⁻¹¹ | 0; 0 |
| Haldane (honeycomb, C = −1): R_xy, R_xx | 1, 8 × 10⁻⁷ | +1, 0 |

**Sign.** With the current along +x, R_xy = (V_B1 − V_T1)/I = E_y/j_x = ρ_yx = 1/σ_xy. Qinetic's
σ_xy = −(e²/h)C_filled (tutorial 18), so R_xy = −h/(C e²). For C > 0 the edge channels run clockwise.

**Notes.**
* Finite size. Narrow leads or a narrow bar hybridize opposite edges, and the leakage falls as e^{−w/ξ}. A QWZ side
  lead 4 cells wide leaks 6 × 10⁻⁴ of the current past the next probe; 8 cells wide, 10⁻⁶. The second Landau gap
  needs a bar 28 sites wide.
* Do not put E exactly at a channel threshold (a band edge of a lead): there the surface Green function is singular.
  The code warns when N_p is not an integer.
* The resistances carry an error of order η (default 10⁻⁸; `check.py` uses 10⁻¹⁰).
