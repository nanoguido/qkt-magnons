# Longitudinal spin Seebeck effect: magnon chemical-potential model (Cornelissen et al. 2016) and the AFM field sweep

L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB **94**, 014412 (2016),
arXiv:1604.03706 (CPBDW), Sec. III D, Eqs. 29-32, Fig. 11 (equation numbers of arXiv v1). Related, not reproduced
quantitatively: Uchida *et al.*, APL **97**, 172505 (2010) (LSSE, odd in M); Rezende *et al.*, PRB **89**, 014416
(2014) (magnon-accumulation theory of the LSSE); Seki *et al.*, PRL **115**, 266601 (2015) (Cr2O3); Wu *et al.*,
PRL **116**, 097204 (2016) (MnF2); Rezende, Rodríguez-Suárez and Azevedo, PRB **93**, 014425 (2016) (AFM theory).

**Set-up** (`qinetic/experiments/spin_seebeck.py`): substrate | magnet (thickness d) | Pt, with a linear phonon
temperature across the magnet and T_m = T_p. The bulk current J = −sigma_m ∇mu − (L/T)∇T vanishes at the
substrate and equals g_s-limited leakage into the Pt at the top. The exact 1D solution keeps the finite-thickness
factors of the Pt film. The inverse spin Hall field is E = theta <J>/sigma_e and sigma_SSE = d E/ΔT (Eq. 29).

**Reference** (`reference.py`): Eq. 30 (closed sigma_SSE(d)), Eqs. 31-32 (opaque and transparent saturation), L from
Table I with tau = 0.1 ps, Table II, t_Pt = 10 nm, T0 = 300 K (Fig. 11 caption), and the statement "saturation
~ 0.1-1 µV/K". No figure is digitized.

**How each parameter was fixed**

| quantity | paper | here |
|---|---|---|
| sigma_m, l_m, g_s, Pt | Table II (5e5 S/m, 9.4 µm, 9.6e12 S/m², 2e6 S/m, 1.5 nm, 0.11) | as quoted |
| L | Table I, tau = 0.1 ps: 1.647e4 A/m | as quoted (`reference.L_table`) |
| Pt spin conductance | Eq. 30 contains 1 + 2 g_s l_s/sigma_e, i.e. sigma_e/2 as in Eq. 1 | `spin_factor` = 1/2, the same default as the nonlocal set-up |
| Pt thickness factors | Eq. 30 assumes t >> l_s | kept: lsse_1d = tanh(t/2l_s) × Eq. 30 up to tanh(t/l_s) in G_N (2.6e-10 at t = 10 nm) |
| AFM (not in CPBDW) | — | `model.toml`: MnPS3 exchange (J1, J2, J3), easy axis K S = −0.0086 meV (classical single-ion form), relaxed for every field; tau = 1 ps, l_m = 1 µm, g_s = 1e13 S/m², 1 µm film, layers 6.5 Å apart (all illustrative inputs) |
| FM vs T (not in CPBDW) | — | the YIG stand-in of `../cornelissen2016_nonlocal_pt/model.toml`, tau = 0.1 ps, l_m = 9.4 µm, g_s(T) from the band weight sum eps(−dn/de) (generalized Eq. 10, g_mix = 1.6e14), 1 µm film |

**Outcome** (`results/report.json`, figure `results/cornelissen2016_lsse.pdf`):

| check | paper | here |
|---|---|---|
| sigma_SSE(d/l_m) (Fig. 11, Eq. 30) | closed form | exact 1D = tanh(t/2l_s) × Eq. 30, dev. 2.6e-10 |
| saturation | "0.1-1 µV/K" | 0.449 µV/K |
| transparent saturation (Eq. 32) | l_s L theta/(t T0 sigma_e) | 0.453 µV/K (the bulk is the bottleneck: g_s l_m = 9e7 >> sigma_m = 5e5) |
| opaque saturation (Eq. 31) | g_s l_s l_m L theta/(t T0 sigma_e sigma_m) | reached for g_s = 1e8 S/m² (0.998) |
| saturation length | "saturates on the scale l_m" | half saturation at d = 1.32 l_m |
| thin film | — | sigma_SSE ∝ d² (slope 2.0000) |
| FM: M → −M | LSSE odd in M (Uchida 2010) | exactly −1 |
| AFM: B → −B, B = 0 | odd in B, zero at B = 0 for a collinear AFM (Seki 2015, Wu 2016, Rezende 2016) | L(0)/max|L| = 2e-16, odd |
| AFM below the spin-flop | signal grows as the lower mode softens (Rezende 2016) | |L| grows monotonically, gap = gap0 − B to 1e-14 |
| AFM above the spin-flop | signal jumps (Wu 2016: MnF2) | **not computed**: in the canted phase the spin charge of the engine (diagonal S^z in the local frames) is not conserved; flagged (nan) |

**Open.** (i) The spin-flop jump needs the S^z current of a canted order, which conserves total S^z only together with
the terms linear in the bosons; the engine's spin observable is collinear. (ii) The 1D model leaves out the
interfacial (T_e − T_m) spin Seebeck term, the Kapitza resistances and l_mp, as CPBDW do. CPBDW themselves note
that a phonon-temperature gradient can give an LSSE even when bulk magnon transport is frozen by a large field.

**Running.** `python run.py` for the full field sweep (about 10 minutes; cluster:
`sbatch --array=0-0 benchmarks/cluster/bench.sbatch cornelissen2016_spin_seebeck`), or `python run.py --quick` for
5 fields at 20 K (≈ 30 s); then `python compare.py`, which accepts either. The checks above are from the quick run;
the full run adds 10 and 40 K and the fine field grid. `quick_test.py` runs in the test suite.
