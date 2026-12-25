# Verification report: qkt-magnons against published magnon responses

Status as of 2026-12-25. Converged runs are pending on the cluster; the numbers below come from exact checks and
small grids. Every case folder has its full README, reference implementation and acceptance criteria.

## Summary

| case | observable | agreement with the paper | status |
|---|---|---|---|
| Zyuzin & Kovalev, PRL 117, 217203 (2016) | spin Nernst, honeycomb AFM | bands, Berry curvature: 1e-14. α^s = their Eq. (15) / 2 (counting convention) | passes, factor 2 explained |
| Cheng, Okamoto & Xiao, PRL 117, 217202 (2016) | spin Nernst, MnPS3 parameters | spectrum: 1e-13. Extremum and sign reversal: cluster run | running |
| Kondo & Akagi, PRR 4, 013186 (2022) | nonlinear spin Nernst (τ¹), strain | 1e-13 **after adding the τ¹ magnetization term** (see below) | passes with correction |
| Ishizuka & Sato, PRB 100, 224411 (2019) | magnon shift current (light) | their general formula Eq. (10): 1e-13. No sign change in the band | differs: under review |
| Owerre, J. Appl. Phys. 120, 043903 (2016) | thermal Hall, honeycomb FM | bands, curvature, Chern: 1e-14; κ_xy vs Eq. (12): 4e-12; high-T limit: 3e-9 | passes; low-T law is T⁴, not T² |
| Mook, Henk & Mertig, PRB 89, 134409 (2014) | thermal Hall, kagome FM | H(k) (Eqs. 18-22), boundaries (Eqs. 27, 28), Chern numbers of Fig. 6(d): exact; kappa(T) = Eq. 12 to 1e-13; kappa_lim(0.1) = 4.3318 vs 4.33; 4-6 % off at 0.75, 0.5 and in T_s | agrees; two 4-6 % differences open |
| Chern, Zhang & Kim, PRL 126, 147201 (2021) | thermal Hall, Kitaev–Γ, in-plane field | spectrum: 1e-15; theorems, Chern numbers, sign: yes. Magnitude, set 1: 0.73×; set 2: not reproduced | differs: set 1 explained, set 2 open |
| Kuwabara & Nasu, PRB 114, 105107 (2026) | nonlinear thermal Hall (τ⁰) | their Fig. 5 | passes |
| Ghader, NJP 23, 053022 (2021) | bilayers | — | in preparation |

## Conventions: theirs and ours

| quantity | qkt-magnons | differences found in the papers |
|---|---|---|
| exchange | H = Σ_pairs J S_i·S_j, each bond once, J > 0 AFM | FM papers use −J (Owerre, Mook): J_ours = −J. Cheng: "factor 2 converted" relative to Wildes; taken as each bond once |
| DMI | D ν_ij ẑ·(S_i × S_j), Kane–Mele ν_ij = sign[(d1 × d2)_z] | orientation not stated in most papers. We fix it by matching the Berry curvature to the paper's closed formula (Owerre: D_ours = +D; Mook: −D). Otherwise we compare only quantities that do not depend on the sign of D |
| single-ion anisotropy | K (S^z)², K < 0 easy axis; `quantum_anisotropy` gives −K(2S−1)n | Cheng: K = Kc(2S−1)/S, the same; "KS = −0.0086" is ambiguous, so both readings are run. Kondo: large-S 2κS (`quantum_anisotropy = false`) |
| lengths | nearest-neighbour distance 1 | lattice constant 1 (Zyuzin, Kondo, Cheng): k_theirs = √3 R k_ours, Ω_ours = 3 Ω_theirs. The map is always found by matching bands to machine precision |
| Hall coefficients | per unit cell, j = −κ∇T; ħ = k_B = 1. Per area = /cell_area (dimensionless for spin Nernst in 2D) | papers report per area or per layer; sometimes the units are not stated (Cheng) or do not match the numbers (Kondo Fig. 5b) |
| spin | counted in units of −ħẑ: a magnon on an up site counts +1 | Kondo: J^S = ħ(J↑ − J↓), so j_ours = −J^S/ħ. Zyuzin: same as ours |
| magnon counting | each physical magnon once (reduced or Nambu basis with 1/2) | Zyuzin's Eq. (15) sums both Nambu blocks, which counts each magnon twice. Cheng (Eq. 10) counts once, as we do |
| transport vs local current | linear order: local + dM/dT. Second order: Moyal (τ⁰) included; **τ¹ magnetization term not yet included** | Kondo's τ¹ coefficient is the transport current (non-equilibrium magnetization subtracted) |
| light | in-plane electric field, Aharonov–Casher phase (minimal coupling) | Ishizuka–Sato: ac magnetic field along the order, staggered Zeeman g_A ≠ g_B. Reproduced by passing their vertex to the optics engine |
| frames (Kitaev) | `frame = "kitaev"`, crystal axes from `theta_z` | Chern–Zhang–Kim: `theta_z = 180` gives their a = [11−2], b = [−110], c = [111] exactly |

## Corrections to the code

1. **dM/dT is now analytic** (`responses.magnetization(..., dT=True)`). The transport Hall coefficient is the local
   term plus dM/dT, and below the gap the two cancel to 1 part in 10²–10⁴. The old central difference (step 0.01 T)
   gave errors of −0.36 % at T = 0.1, −1.8 % at 0.05 and −28 % at 0.02 (honeycomb FM). Now it agrees with the
   Matsumoto–Murakami formula to 1e-9 for heat and spin. The results of the paper (k_BT = J1) were unaffected
   (error 1e-5). New test: `tests/test_benchmarks.py::test_transport_hall_low_temperature`.
2. **c1 and c2 at ρ → 0.** `linear_MM` returned NaN when E/T > 709. Now c1 = c2 = 0 in that limit.

**Pending (a physics decision):**

3. **τ¹ magnetization term at second order.** With one extra term the package matches Kondo & Akagi to 1e-13:
   α^(1),transport = α^(1),local + d_T G, where G is the magnetization of the τ-linear Drude distribution. The same
   question arises for heat (it enters the FM heater trefoil). We must decide whether the second-order "transport"
   coefficient includes it, and check what the manuscript reports at τ¹.

**Features the benchmarks asked for:**

- Fermionic statistics in the optics engine (Ishizuka–Sato spinon chains): planned for v0.6.
- A `[light] coupling = "zeeman_z"` input with per-site g factors.
- A k-dependent damping (Gilbert form).
- 3D lattices (diamond, coupled chains).

## Physics differences found in the papers

These are reported here in neutral terms; each needs a careful second look before any contact with the authors.

| paper | statement | what we find |
|---|---|---|
| Zyuzin & Kovalev | Eq. (15), Eq. (17) | consistent with each other, and 2× the per-magnon sum (counting convention) |
| Zyuzin vs Cheng | no sign change vs sign change of α^s(T) | the cluster run will show which ingredient (anisotropy, J2, J3) produces the sign change |
| Owerre | κ_xy ∝ T² at low T (Eq. 16) | the full κ_xy goes as T⁴; T² is the local part, cancelled by the magnetization current. Eqs. (7) and (8) differ by a sign |
| Kondo & Akagi | current along +y for J1 < J2; units of Fig. 5(b); footnote 68 | Eq. (10) gives J^S_y < 0; the numbers of Fig. 5(b) correspond to lattice constant 1; a (∇_xT)(∇_yT) term exists |
| Ishizuka & Sato | sign change of the shift current inside the band (Eqs. 25, 28, 29; Fig. 2a) | the off-diagonal current element of Eq. (24) differs from their own Bogoliubov transform (δ → −δ). With it, there is no sign change. **To be re-derived by hand before we conclude anything** |
| Chern, Zhang & Kim | Fig. 2 magnitudes; Chern number 0 for field along b | set 1: their Eq. (S3) as printed (cell phases, Zeeman h instead of h/S) reproduces their curve; the bond-vector form gives 0.73×. Set 2: open. Field along b: the bands touch, so the Chern numbers are undefined (κ = 0 either way) |
