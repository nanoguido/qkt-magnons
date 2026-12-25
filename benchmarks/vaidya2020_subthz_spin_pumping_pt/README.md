# Vaidya et al. (2020): sub-THz spin pumping from MnF₂ into Pt — the detector chain

P. Vaidya *et al.*, *Subterahertz spin pumping from an insulating antiferromagnet*, Science **368**, 160 (2020),
arXiv:2005.01203. BibTeX: `bib.txt`.

**What is compared.** This case tests the detector half of `experiments/photocurrent_detection.py`: the interface
spin conductance with back-flow into Pt and the inverse spin Hall voltage. It uses a published measurement and
the formula the authors used to analyse it (their Eq. 4). No magnon bands are involved. `model.toml` holds the
material and detector parameters. The case also gives the experimental scale against which light-driven magnon
photocurrents should be measured.

| quantity | paper | here |
|---|---|---|
| Pt | d_N ≈ 4 nm, θ ≈ 0.08, λ ≈ 1.4 nm, σ ≈ 4·10⁶ S/m | `PtDetector` with these values |
| MnF₂ | H_A/H_E ≈ 1.8 % (fields 0.82 T / 47.05 T), α ≈ 0.5·10⁻³ | same; γ = γ_e |
| drive | 240 GHz resonance, circular, B⊥ ≈ 200 mG | precession factor P = (H_A/H_E)(γB⊥)²/(α²ω_R) |
| measured | V_ISHE ≈ 25 nV → g_r ≈ 2.86·10¹⁸ m⁻² ≈ 0.66 e²/h per cell area | L (lead distance) is not printed in the main text |

**Mapping.** Eq. (4) is the product of three pieces. The bare pumped spin current is (ħ/4π)g_r P. The back-flow
factor is 1/(1 + G_s r_N), with G_s = e²g_r/h and r_N = 2λ coth(d_N/2λ)/σ. The ISHE gives
⟨j_c⟩ = θ(2e/ħ)j_s(λ/d_N)tanh(d_N/2λ) and V = ⟨j_c⟩L/σ. `PtDetector.pumping_voltage` composes exactly these
pieces. The same `voltage` and `G_eff` are used for magnon photocurrents in `detect`.

## Outcome (`run.py` + `compare.py`, local, < 1 s; `quick_test.py`)

| paper | here |
|---|---|
| Eq. (4) | `PtDetector` = Eq. (4) to 4·10⁻¹⁶ for g_r = 10¹⁶ … 10²¹ m⁻² |
| g_r ≈ 2.86·10¹⁸ m⁻² from V ≈ 25 nV | recovered (10⁻¹⁶) **if L = 0.10 mm**; L is the one number not printed in the main text |
| ≈ 0.66 e²/h per unit cell area | 0.68 for the (001) face a² (a = 4.873 Å); 0.46 for a·c |
| H_A/H_E ≈ 1.8 % | 0.82/47.05 = 1.74 % |
| — | spin current entering Pt: (2e/ħ)j_s ≈ 4.0·10⁴ A/m², back-flow G_s r_N = 0.087 |

**Experimental scale for the photocurrents of the other cases** (`compare.py`):

- Fujiwara et al.'s own estimate (σ_inj ≈ 3·10⁻²² C²/J at E = 10⁴ V/cm, exchange striction) is 9·10⁵ A/m².
  That is ~23 times the current pumped in this experiment, so it would be measurable with the same Pt if it
  reached the contact.
- The Aharonov–Casher photocurrent of a kagome ferromagnet at its transition (wang2024 case), driven by the same
  microwave (E = cB), is 2·10⁻¹⁵ of the pumped current. It is not measurable.

Status: **agrees** (detector formula exact; numbers consistent once L ≈ 0.1 mm).

## Open

- The lead distance L is needed to turn the measured 25 nV into g_r. The supplementary material may give it.
  If it differs from 0.10 mm, the quoted g_r and Eq. (4) are not consistent with the printed parameters.
- Conventions for the back-flow (coth(d/2λ) in Eq. 4 vs coth(d/λ) in Tserkovnyak's form) and for 2e/ħ vs e/ħ vary
  in the literature. `PtDetector` follows Eq. (4).
