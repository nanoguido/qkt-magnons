# Cheng, Okamoto and Xiao (2016): magnon spin Nernst effect with MnPS3 parameters

R. Cheng, S. Okamoto and D. Xiao, *Spin Nernst Effect of Magnons in Collinear Antiferromagnets*, PRL **117**, 217202
(2016), arXiv:1606.01952.

**Model** (their Eq. 1, plus J2 and J3 for MnPS3):
H = J1 Σ⟨ij⟩ S_i·S_j + D2 Σ⟨⟨ij⟩⟩ ξ_ij·(S_i × S_j) + Kc Σ (S_i^z)², with S = 5/2 and, in meV, J1 = 1.54,
J2 = 0.14, J3 = 0.36 and "KS = −0.0086".

**Reference.**
- The closed spectrum of the J1-D2-K model (Eq. 6), compared frame-independently through |f(k)| and g(k).
- Two statements of the text about Fig. 3: the extremum of α^s_xy lies at T ≈ 23 K and D2 ≈ 0.21 meV, and the sign
  reversal with T persists for every D2. The figures themselves are not digitized.

**How each parameter was fixed (with the ambiguities)**

| quantity | paper | here |
|---|---|---|
| anisotropy | Eq. (3) uses K = Kc(2S−1)/S; Fig. 2 gives "KS = −0.0086" | A (default): K·S = Kc(2S−1) = −0.0086, so Kc = −0.00215. B: Kc·S = −0.0086, so Kc = −0.00344 |
| J2, J3 | quoted in Fig. 2 but absent from Eqs. (1) and (3) | variants A and B include them as Heisenberg shells 2 and 3; C leaves them out |
| exchange convention | "factor of 2 ... converted" relative to Wildes et al. | values used as quoted: each bond counted once |
| sign of α^s | depends on the orientation of ξ_ij, not fixed in the paper | only the extremum location and the sign reversal are compared |
| units of α^s | not stated | per area, dimensionless (units of k_B) |

**Outcome:** `results/report.json`; figure: `results/cheng2016_map.pdf`.
