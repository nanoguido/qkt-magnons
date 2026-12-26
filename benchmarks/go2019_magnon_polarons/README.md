# Go, Kim and Lee (2019): topological magnon polarons in a square-lattice ferromagnet

G. Go, S. K. Kim and K.-J. Lee, *Topological magnon-phonon hybrid excitations in two-dimensional ferromagnets with
tunable Chern numbers*, PRL **123**, 107201 (2019), arXiv:1907.02224.

**Model** (their Eqs. 1–4):
- magnons: ω_m = 2JS(2 − cos k_x − cos k_y) + H_eff;
- flexural phonons: ω_p = ω₀√(4 − 2cos k_x − 2cos k_y), with ħω₀ = 10 meV and S = 3/2;
- Kittel coupling: H_mp = κ Σ_i Σ_e (S_i·e)(u^z_i − u^z_{i+e}).

The calculation uses the package's magnon-phonon hybrid (`[[magnetoelastic]]`).

| quantity | paper | here |
|---|---|---|
| coupling | κ Σ_e (S·e)(u_i − u_{i+e}) | Λ[e, z] = −κ on the bond to i + e. The on-site terms cancel over the four neighbours |
| phonons | Φ(k) = Mω₀²(4 − 2cos k_x − 2cos k_y) | mass 1, nearest-neighbour spring ω₀² = 100 meV² |
| H_eff | K_z S + B | field Bz = H_eff |
| Chern number | Berry curvature of the BdG eigenstates | lattice (Fukui–Hatsugai–Suzuki) number of the lower particle band, bosonic metric |
| κ | 10 meV/Å (Figs. 2, 3) | 0.6 (package units). The phase diagram does not depend on κ while the gaps stay open |

**Checks:**
- The uncoupled bands agree with the paper at Γ, X and M (exact).
- The coupling opens the crossings, and the magnon polarons carry |C| = 0, 1 and 2, the three phases of their
  Fig. 1(b).

**Difference with Fig. 1(b).** Here the C = 2 ↔ 0 boundary lies on the line 4JS + H_eff = 2ħω₀, where the magnon and
phonon branches exchange order at X. The index of the paper's own two-band d-vector model (Eqs. 14–19) puts it there:
the in-plane d vector vanishes at Γ, X, X' and M with windings −1, +1, +1 and −1, so
C = ½[−sgn d_z(Γ) + 2 sgn d_z(X) − sgn d_z(M)]. The full BdG calculation agrees with this index at 98.8 % of the grid
points; the rest lie on the lines. In their figure the boundary follows instead the curve 4H_eff·J·S = (ħω₀)², where
the branches stop crossing near Γ. Between the two curves there are two concentric crossing rings around Γ, whose
contributions cancel. The C = 1 ↔ 2 boundary, 8JS + H_eff = 2√2 ħω₀, agrees with the figure.

Figure: `results/go2019_fig1b.png`. The production grid runs on the cluster.
