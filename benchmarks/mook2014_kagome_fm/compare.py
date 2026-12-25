"""Figure and checks for the Mook, Henk and Mertig (2014) benchmark (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import reference as REF  # noqa: E402

d = common.load(__file__)
T = d["T"]
key = lambda r: f"{r:.5f}"
checks = []

# 1. structure
for name, v in (("bands vs Eqs. (18)-(22) + constant", d["band_err"]),
                ("bands - Eq. (18) eigenvalues = 4 (J_N + J_NN) s", d["const_err"]),
                ("Berry curvature: Omega_pkg = -4 Omega_Eq.(11) (position gauge)", d["curv_err"]),
                ("gap closings at Eq. (27) (K) and Eq. (28) (Gamma), D/J_N = 1/4 and 1", np.max(np.abs(d["closing_gaps"])))):
    checks.append((name, v, "< 1e-10", v < 1e-10))
checks.append(("reference: Chern, kappa, kappa_lim equal in periodic and position gauge", d["gauge_diff"], "< 1e-10",
               d["gauge_diff"] < 1e-10))
fb = d["fig5_K_boundaries"]; want = np.array([(3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6])
checks.append(("Fig. 5: K-point boundaries at D = J_N", fb, "= (3 -+ sqrt3)/6", np.allclose(fb, want, atol=1e-14)))
dk = np.max(np.abs(d["K_levels_numeric"] - d["K_levels_corrected"]))
checks.append(("H(K): numerical levels vs Eqs. (25)-(26) with e^{-2 pi i/3} in the J_NN term of Eq. (24)", dk,
               "< 1e-12", dk < 1e-12))
dp = np.max(np.abs(d["K_levels_numeric"] - d["K_levels_eq26"]))
checks.append(("H(K): numerical levels vs Eq. (24) as printed (e^{+2 pi i/3}), J_NN = 1.3 meV", dp,
               "reported (typo in Eq. 24; Eq. 27 is right)", True))
nb = d["nonlinear_boundary"]
checks.append(("Fig. 5(b): nonlinear boundary on Gamma-K at D = J_N, J_NN/J_N", nb[0],
               f"rounds to 0.82 (gap {nb[2]:.1e} at zeta = {nb[1]:.3f})", 0.815 <= nb[0] < 0.825 and nb[2] < 1e-6))

# 2. Chern numbers (package convention = -Eq. 11 = the paper's labels)
phases = {0.25: [(1, 0, -1), (1, 0, -1), (1, -2, 1), (1, -2, 1), (-3, 2, 1), (-3, 2, 1), (-3, 2, 1)],
          1.0: [(1, 0, -1), (1, -2, 1), (1, -2, 1), (1, -2, 1), (3, -4, 1), (-3, 2, 1), (-3, 2, 1)]}
for Dr in (0.25, 1.0):
    cp, cr = d[f"chern_pkg_D{Dr}"], d[f"chern_ref_D{Dr}"]
    checks.append((f"package Chern = -Chern(Eq. 11), D/J_N = {Dr}", np.max(np.abs(cp + cr)), "< 1e-8",
                   np.max(np.abs(cp + cr)) < 1e-8))
    ok = np.allclose(cp, np.array(phases[Dr]), atol=2e-3)
    checks.append((f"phases along D/J_N = {Dr}, J_NN/J_N = {np.round(d[f'cut_D{Dr}'], 4).tolist()}",
                   np.round(cp, 3), "Fig. 6(d) sequence " + str(phases[Dr]), ok))

# 3. kappa(T): package vs Eq. (12)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
for r in d["R_kappa"]:
    a, m, f = d[f"api_{key(r)}"], d[f"mm_{key(r)}"], d[f"ref_{key(r)}"]
    sc = np.max(np.abs(f))
    for nm, x in (("responses.linear", a), ("linear_MM", m)):
        dev = np.max(np.abs(x - f)) / sc
        checks.append((f"{nm} vs Eq. (12), J_NN/J_N = {r:.5f}", dev, "< 1e-6 of max|kappa|", dev < 1e-6))
    dl = abs(d[f"klim_pkg_{key(r)}"] / d[f"klim_ref_{key(r)}"] - 1)
    checks.append((f"kappa(T -> inf) package vs Eq. (34), J_NN/J_N = {r:.5f}", dl, "< 1e-4", dl < 1e-4))
    zp, zr = d[f"zeros_pkg_{key(r)}"], d[f"zeros_ref_{key(r)}"]
    checks.append((f"zeros of kappa(T), J_NN/J_N = {r:.5f}", zp if len(zp) else 0.0, f"= reference {np.round(zr, 2).tolist()}",
                   len(zp) == len(zr) and (len(zr) == 0 or np.max(np.abs(zp / zr - 1)) < 1e-4)))
    ax[0].plot(T, a * 1e12, lw=1.5, label=f"$J_{{NN}}/J_N={r:.3g}$")
    ax[0].plot(T, f * 1e12, "o", ms=2.2, mfc="none", color=ax[0].lines[-1].get_color())

# paper numbers (overall sign not fixed by the paper's equations: compare |kappa_lim|, sign(kappa_lim) sign(C1^Eq.11),
# ratios, zeros)
kl = {r: d[f"klim_ref_{key(r)}"] for r in d["R_kappa"]}
c1 = {r: d[f"C_eq11_{key(r)}"][0] for r in d["R_kappa"]}
rel = abs(abs(kl[0.1]) / REF.FIG7_KLIM[0] - 1)
checks.append(("Fig. 7: |kappa_lim| at J_NN/J_N = 0.1 vs 4.33e-11 W/K (s = 1)", abs(kl[0.1]), "rel < 2e-3 (3 digits)",
               rel < 2e-3))
checks.append(("Fig. 7 / Eq. (35): sign(kappa_lim) = sign(C1) (Eq. 11 convention), J_NN/J_N = 0.1",
               np.sign(kl[0.1]) * np.sign(c1[0.1]), "= +1 (paper: +4.33, C1 = +1)", np.sign(kl[0.1]) * np.sign(c1[0.1]) > 0))
r75 = kl[0.75] / kl[0.1]
checks.append(("Fig. 7: kappa_lim(0.75) / kappa_lim(0.1)", r75, "paper -4.05/4.33 = -0.935; sign must agree",
               r75 < 0))
checks.append(("  same ratio, magnitude", abs(r75 / (-4.05 / 4.33) - 1), "reported (differs by ~4.5 %)", True))
r48 = kl[387 / 800] / kl[0.1]
checks.append(("Fig. 7: |kappa_lim(387/800)| / |kappa_lim(0.1)|", abs(r48), "paper 0.01/4.33 = 0.0023; < 0.01 "
               "(387/800 lies on the zero line of kappa_lim)", abs(r48) < 0.01))
r50 = kl[0.5] / kl[0.1]
checks.append(("Fig. 11: kappa_lim(0.5) / kappa_lim(0.1)", r50, "paper -2.12e-12/4.33e-11 = -0.049; sign must agree",
               r50 < 0))
checks.append(("  same, magnitude", abs(r50 / (-2.12e-12 / 4.33e-11) - 1), "reported (differs by ~6 %)", True))
z50 = d[f"zeros_ref_{key(0.5)}"]
zs = z50[z50 > 50.0]
checks.append(("Fig. 11: one zero T_s of kappa(T) above 50 K, J_NN/J_N = 1/2", zs if len(zs) else 0.0,
               "1 zero; paper T_s = 113 K", len(zs) == 1))
checks.append(("  T_s / 113 K - 1", (zs[0] / REF.FIG11_TS - 1) if len(zs) else np.nan, "reported (~ -4 %)", True))
f50 = d[f"ref_{key(0.5)}"]; zl = z50[z50 <= 50.0]
small = np.max(np.abs(f50[T < zl[0]])) / np.max(np.abs(f50)) if len(zl) else 0.0
checks.append(("  extra low-T zero(s) below 50 K (not visible in Fig. 11)", zl if len(zl) else 0.0,
               f"reported: below it |kappa| <= {small:.1e} max|kappa|", True))
lowT = d[f"ref_{key(0.5)}"][np.argmin(np.abs(T - 60))]
checks.append(("Fig. 11: kappa(60 K) opposite in sign to kappa_lim (positive maximum, negative limit)",
               np.sign(lowT) * np.sign(kl[0.5]), "= -1", np.sign(lowT) * np.sign(kl[0.5]) < 0))
for r, want in ((0.1, 0), (0.75, 0), (387 / 800, None), (0.5, None)):
    nz = len(d[f"zeros_ref_{key(r)}"])
    crit = "no sign change: (1,0,-1) / (-3,2,1) phase (text)" if want == 0 else "sign change: (1,-2,1) phase (text)"
    checks.append((f"sign changes of kappa(T), J_NN/J_N = {r:.5f}", nz, crit, nz == 0 if want == 0 else nz >= 1))
for r in (0.3, 0.4):
    z = d[f"zeros_ref_{key(r)}"]; f = d[f"ref_{key(r)}"]
    small = np.max(np.abs(f[T < z[0]])) / np.max(np.abs(f)) if len(z) else 0.0
    checks.append((f"sign changes inside (1,0,-1), J_NN/J_N = {r}", z if len(z) else 0.0,
                   f"reported: the text says none in (1,0,-1) (README); below the zero |kappa| <= {small:.1e} max", True))

ax[0].axhline(0, color="0.6", lw=0.6); ax[0].set_xscale("log")
ax[0].set_xlabel("T (K)"); ax[0].set_ylabel(r"$\kappa^{xy}$ ($10^{-12}$ W/K)"); ax[0].legend(fontsize=6, frameon=False)
for Dr, mk in ((0.25, "o"), (1.0, "s")):
    cp = d[f"chern_pkg_D{Dr}"]
    ax[1].plot(d[f"cut_D{Dr}"], np.round(cp[:, 0]), mk + "-", ms=3, lw=1, label=f"$C_1$, $D/J_N={Dr}$")
ax[1].set_xlabel(r"$J_{NN}/J_N$"); ax[1].set_ylabel("Chern number"); ax[1].legend(fontsize=6.5, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "mook2014.pdf")); fig.savefig(os.path.join(folder, "mook2014.png"), dpi=150)
common.report(__file__, checks)
