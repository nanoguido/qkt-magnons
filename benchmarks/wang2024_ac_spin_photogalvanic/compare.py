"""Figure and checks for the Wang-Zhu-Su benchmark (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402

d = common.load(__file__)
dl = d["deltas"]; gms = [float(x) for x in d["gammas"]]
NS = sorted({int(k.split("_")[1][1:]) for k in d if k.startswith("pkg_N")})
N_MAIN, N_CONV = NS[0], NS[-1]
pkg = {gm: d[f"pkg_N{N_MAIN}_g{gm}"] for gm in gms}        # columns: total_x, inj_x, coh_x, vertex_x, total_y
checks = []

# 1. bands (Fig. 3a): J = 1, D = 0.3, eta = 2
b0 = d["bands"][0]
dev = max(np.max(np.abs(b0[0:3] - REF.FIG3A[0.0]["G"])), np.max(np.abs(b0[3:6] - REF.FIG3A[0.0]["K"])))
checks.append(("bands at Gamma and K, delta = 0, vs Fig. 3(a)", dev, "< 0.1 (read by eye)", dev < 0.1))
b5 = d["bands"][1]
checks.append(("K-point gap at delta = 0.05 (delta_c, eta = 2)", b5[4] - b5[3], "< 1e-6", b5[4] - b5[3] < 1e-6))
checks.append(("crossing energy at K, delta_c, vs Fig. 3(a) ~2.9", b5[3], "2.8 - 3.0", 2.8 < b5[3] < 3.0))
checks.append(("the -K gap stays open at delta_c (valley-selective transition, non-reciprocal bands)", b5[7] - b5[6],
               "> 1", b5[7] - b5[6] > 1))
# 2. symmetry
s = np.max(np.abs(pkg[gms[-1]][:, 0]))
checks.append(("J(delta = 0) / max J (kagome: inversion)", abs(pkg[gms[-1]][0, 0]) / s, "< 1e-10",
               abs(pkg[gms[-1]][0, 0]) / s < 1e-10))
for key in ("pol_0.03", "pol_0.05"):
    p = d[key]; L0, L2, Cc = p[0:2], p[2:6], p[6:8]
    v = max(np.abs(L0).max(), np.abs(Cc).max()) / np.abs(L2).max()
    checks.append((f"C3 ({key}): |polarization-independent| and |helicity-odd| / |trefoil|", v, "< 2e-2 (grid)", v < 2e-2))
# 3. shape vs Fig. 3(b)
for gm in gms:
    J = pkg[gm][1:, 0]
    one = bool(np.all(np.sign(J) == np.sign(J[0])))
    checks.append((f"J_x(delta) keeps one sign on (0, 0.08], gamma = {gm} (paper total: one sign except a spike at delta_c)",
                   float(one), "1", one))
inj = pkg[gms[-1]][:, 1]
pk = dl[np.argmax(np.abs(inj))]
checks.append(("delta of the injection maximum, smallest gamma (paper: 0.049)", pk, "0.045 - 0.055", 0.045 <= pk <= 0.055))
i25, i75 = np.argmin(np.abs(dl - 0.025)), np.argmin(np.abs(dl - 0.075))
ratio = pkg[gms[-1]][i75, 0] / pkg[gms[-1]][i25, 0]
checks.append(("J(0.075) / J(0.025): package (paper total ~ 9.7, Drude ~ 9.3): DIFFERS, see README", ratio,
               "recorded", True))
c = d[f"pkg_N{N_CONV}_g{gms[-1]}"][:, 0]
dev = np.max(np.abs(c[1:] / pkg[gms[-1]][1:, 0] - 1))
checks.append((f"N = {N_CONV} vs N = {N_MAIN}, gamma = {gms[-1]}", dev, "< 2e-2", dev < 2e-2))
# 4. magnitude (Sec. III.2)
mg = d["magnitude"]; claim = REF.magnitude_claim()
checks.append(("sigma (C^2/J) at delta_c, Lu2V2O7 units: package / paper's 1e-2 e/V", mg[3] / claim["sigma"],
               "< 1e-8: the paper's estimate is >= 8 orders too large", mg[3] / claim["sigma"] < 1e-8))

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
blue = {gms[0]: "#9cc3e6", gms[1]: "#4a8fcf", gms[2]: "#0b3d7a"}
for gm in gms:
    ax[0].plot(dl, pkg[gm][:, 0], color=blue[gm], lw=1.6, label=fr"total, $\gamma={gm}$")
ax[0].plot(dl, pkg[gms[-1]][:, 1], color="#0b3d7a", ls="--", lw=1.0, label="injection part")
ax[0].plot(dl, pkg[gms[-1]][:, 2] + pkg[gms[-1]][:, 3], color="#0b3d7a", ls=":", lw=1.0, label="shift part (coh + vertex)")
ax[0].axvline(REF.DELTA_C, color="0.8", lw=0.6)
ax[0].set_xlabel(r"$\delta$"); ax[0].set_ylabel(r"$J^z_x$, $E\parallel x$ (code units, unit amplitude)")
ax[0].legend(fontsize=6, frameon=False)
r = REF.FIG3B
ax[1].plot(r["total"]["delta"], r["total"]["value"], "o-", color="0.3", ms=3, label="paper total (read)")
ax[1].plot(r["drude"]["delta"], r["drude"]["value"], "s--", color="0.6", ms=3, label="paper Drude (read)")
ax[1].set_xlabel(r"$\delta$"); ax[1].set_ylabel(r"$\eta^{xxx}$ ($10^{-3}$ eV$^{-1}$, paper)")
ax[1].legend(fontsize=6, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "wang2024.pdf")); fig.savefig(os.path.join(folder, "wang2024.png"), dpi=150)
common.report(__file__, checks)
