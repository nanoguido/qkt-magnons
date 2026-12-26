# 12 · NV relaxometry

**Goal:** compute the relaxation rate of an NV centre held above a 2D magnet, as a function of height, NV frequency
and temperature, and compare it with the spin-wave law.

**Physics.** Thermal magnons make a fluctuating stray field. Its component at the NV frequency f flips the NV spin.
The dipolar field of a magnon of wavevector q decays as e^{−qd} with the height d, so the NV picks the magnons with
ε(q) = hf: for a ferromagnet 1/T₁ ∝ ω coth(ħω/2k_BT) e^{−2q_ω d}, with q_ω from ε(q_ω) = ħω.

**Publication:** S. Chatterjee, J. F. Rodriguez-Nieva, E. Demler, Phys. Rev. B **99**, 104425 (2019), Eq. (16).
Honeycomb ferromagnet, S = 1/2, J = 1 meV, a = 4 Å.

## Run

```bash
qkt run tutorials/12_nv_relaxometry/input.toml -o results/tutorial_12      # about 10 s
python tutorials/12_nv_relaxometry/check.py
```

Output: `experiment_<n>_nv.json` (`heights_m`, `frequencies_Hz`, `rate[frequency][height]` in 1/s) and a log-log
figure per experiment.

## What to look at

* `[units] length_A = 1.0`: the lattice is written in Ångström. Any length unit works if `length_A` matches it.
* One `[[experiment]]` per temperature; heights and frequencies are lists. `B_T = 0.01` instead of
  `frequencies_GHz` gives the two ESR lines of an NV in a field along its axis.
* `linewidth`: magnon broadening as a fraction of hf. The heights and frequencies are chosen so that q_ω a ≤ 0.3
  (the band is still parabolic) and q_ω d ≲ 3.
* `rate` is (Γ_abs + Γ_em)/2 of the m_s = 0 ↔ +1 transition of a spin-1 NV (golden rule, full LSWT S(q, ω) and the
  exact dipolar kernel; no small-q expansion).

## Comparison with the publication (`check.py`)

| quantity | Qinetic | Eq. (16) |
|---|---|---|
| Γ(2 nm)/Γ(5 nm), 2 GHz | 9.287 | 9.279 (e^{−2q_ω d}) |
| Γ(300 K)/Γ(4 K) | 74.9964 | 74.9964 (coth) |
| Γ(4 GHz)/Γ(2 GHz), 2 nm | 0.5419 | 0.5406 |
| Γ / [ω coth e^{−2q_ω d}], 24 points | constant within 0.33 % | constant |
| qubit rate / Eq. (16) | 9.68 | 4π n_s a² = 9.67 |

The last line is the absolute value. The package rate is 4π n_s a² times Eq. (16) (n_s spins per area): a factor π
from C″ = δ in their Eq. (15) where −Im of the retarded correlator is πδ, and two factors 2 in the chain from Eq. (8)
to Eq. (16). The derivation is in `benchmarks/chatterjee2019_nv_relaxometry/README.md`. The functional form is the
paper's claim and agrees within 1 %; the remaining difference is the band curvature at q_ω a = 0.3.

## Try next

* The Néel antiferromagnet: `J = 1.0`, `spins = [1, -1]`, frequencies 10–40 GHz. The paper predicts
  1/T₁ ∝ ω⁴ coth e^{−2q_ω d}, with q_ω = ω/c.
* A gap: add `[field] Bz = 0.01`. No magnon exists below the gap, so the rate drops sharply for hf below it.
* A magnon chemical potential (Du *et al.*, Science **357**, 195 (2017)) is not an input of `[[experiment]] nv`;
  see `benchmarks/du2017_nv_chemical_potential` (Python interface).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_12_bands.png)

**`experiment_1_nv.png`**: virtual experiment 1 (nv)

![virtual experiment 1 (nv)](../../docs/images/tutorial_12_experiment_1_nv.png)

**`experiment_2_nv.png`**: virtual experiment 2 (nv)

![virtual experiment 2 (nv)](../../docs/images/tutorial_12_experiment_2_nv.png)
<!-- /figures -->
