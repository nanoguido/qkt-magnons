# 14 · Edge spin accumulation (magnon spin Nernst effect)

**Goal:** follow the spin Nernst current of an antiferromagnet to the edges of a bar: the spin it piles up there
and the voltage of Pt strips on the edges.

**Physics.** A gradient ∂_xT drives a transverse magnon spin current α_xy∂_xT. Spin piles up at the edges, then
relaxes and diffuses back over λ_m. With open edges the profile is ∝ sinh(y/λ_m)/cosh(w/2λ_m). Pt strips on the
edges absorb part of the current through the interface conductance and turn it into a voltage by the inverse spin
Hall effect.

**Publication:** H. Zhang and R. Cheng, Phys. Rev. Applied **16**, 034035 (2021), Eqs. (5) and (8), Fig. 3.
Magnet: monolayer MnPS3 with the parameters of Cheng, Okamoto, Xiao, PRL **117**, 217202 (2016).

## Run

```bash
qkt run tutorials/14_edge_accumulation/input.toml -o results/tutorial_14      # about 2 s
python tutorials/14_edge_accumulation/check.py
```

Output: `experiment_<n>_edge.json` with `T`, `alpha_xy` (1/(m s K)), `profile[T][y]` (open edges, ħ/m³), `y_m` and
`V_ISHE` (V, Pt strips on both edges).

## What to look at

* The engine gives α_xy, the magnon spin conductivity and the susceptibility from the bands (`tau = "5 ps"`).
  λ_m and the Pt contact are inputs.
* `pt = {...}`: interface conductance per susceptibility `G_s_over_chi` (the G of the paper, m/s), Pt thickness d,
  λ_e, σ_c, θ_SH and the strip length. Without `pt` only the open-edge profile is computed.
* One table per bar width (1, 2, 5, 10 µm with λ_m = 1 µm). The k grid is coarse (`N = 40`): α_xy is not converged,
  but the laws checked below do not depend on it.

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Zhang and Cheng |
|---|---|---|
| s(y)/s(w/2), w = 5λ_m | Eq. (8) to 1e-16, odd in y | sinh(y/λ_m)/sinh(w/2λ_m) (Fig. 3) |
| s_edge(1 µm)/s_edge(5 µm) | 0.468387 | tanh ratio, Eq. (8) |
| s_edge(2 µm)/s_edge(5 µm) | 0.771927 | 0.771927 |
| s_edge(10 µm)/s_edge(5 µm) | 1.01348 | 1.01348 |
| 1/V_ISHE vs coth(w/2λ_m), 4 widths | a straight line (deviation < 1e-15) | Eq. (5): 1/V ∝ η_m + coth(w/2λ_m)(1 + 2η_e coth(d/λ_e)) |

The paper splits up and down magnons, so its η_e is half of the package's (see the convention table in
`benchmarks/zhang2021_edge_accumulation/README.md`). The full Eq. (5) in w and d, its ballistic limit and Eq. (6)
are checked there with the Python interface.

## Try next

* `T = [10.0, 20.0, 30.0, 40.0, 50.0]`: α_xy of MnPS3 changes sign near 30 K (Shiomi *et al.* see a sign change of
  the Pt voltage near 25 K). Use `N = 90` or more before trusting the temperature.
* Change `D = 0.21` to `0.3` (the value Shiomi *et al.* infer): the sign change moves to lower T.
* Drop `pt` and vary `lambda_um`: the edge accumulation saturates once w ≫ λ_m.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_14_bands.png)

**`experiment_1_edge.png`**: virtual experiment 1 (edge)

![virtual experiment 1 (edge)](../../docs/images/tutorial_14_experiment_1_edge.png)

**`experiment_2_edge.png`**: virtual experiment 2 (edge)

![virtual experiment 2 (edge)](../../docs/images/tutorial_14_experiment_2_edge.png)

**`experiment_3_edge.png`**: virtual experiment 3 (edge)

![virtual experiment 3 (edge)](../../docs/images/tutorial_14_experiment_3_edge.png)

**`experiment_4_edge.png`**: virtual experiment 4 (edge)

![virtual experiment 4 (edge)](../../docs/images/tutorial_14_experiment_4_edge.png)
<!-- /figures -->
