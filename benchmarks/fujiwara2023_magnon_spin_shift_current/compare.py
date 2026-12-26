"""Figure and checks for the Fujiwara-Kitamura-Morimoto benchmark (reads results/data.npz written by run.py)."""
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
w = d["omega"]; wmax = float(d["omega_max"]); gms = [float(x) for x in d["gammas"]]
NS = sorted({int(k.split("_")[1][1:]) for k in d if k.startswith("pkg_N")})
N_MAIN, N_CONV = NS[-1], NS[0]
pkg = {gm: d[f"pkg_N{N_MAIN}_g{gm}"] for gm in gms}     # columns: total_x, inj_x, coh_x, vertex_x, total_y
ref = d["ref_eq33"]
inner = (w > 0.2) & (w < wmax - 0.15)
checks = []

# 1. same damping, same k points: package = Eq. (19) (delta2 = gamma)
for gm in gms:
    r = d[f"ref_eq19_samegrid_g{gm}"]
    dev = np.max(np.abs(pkg[gm][:, 0] / r - 1))
    checks.append((f"same k points: max |J_pkg / Eq.19 - 1|, gamma = {gm}", dev, "< 1e-9", dev < 1e-9))
    r = d[f"ref_eq19_g{gm}"]
    band = w < wmax - 0.1
    dev = np.max(np.abs(pkg[gm][band, 0] / r[band] - 1))
    checks.append((f"fine 1D reference: max |J_pkg / Eq.19 - 1|, gamma = {gm}, N = {N_MAIN}, w < w_max - 0.1", dev, "< 5e-3", dev < 5e-3))
# 2. clean limit: quadratic (Richardson) extrapolation in gamma from gamma, gamma/2, gamma/4 against Eq. (33)
#    (the linear one, 2 J(gamma/2) - J(gamma), keeps an O(gamma^2) error of 4 % near the lower band edge)
J0 = (8 * pkg[gms[-1]][:, 0] - 6 * pkg[gms[-2]][:, 0] + pkg[gms[-3]][:, 0]) / 3
dev = np.max(np.abs(J0[inner] / ref[inner] - 1))
checks.append(("max |J_pkg(gamma -> 0) / Eq.33 - 1|, 0.2 < w < w_max - 0.15 (Richardson)", dev, "< 1e-2", dev < 1e-2))
same_sign = bool(np.all(np.sign(pkg[gms[-1]][inner, 0]) == np.sign(ref[inner])))
checks.append(("sign of J_pkg equals the sign of Eq. 33 (same current convention, Eq. 17)", float(same_sign), "1", same_sign))
# 3. linear light, effective time reversal: no injection; no current along y
scale = np.max(np.abs(pkg[gms[-1]][:, 0]))
inj = max(np.max(np.abs(pkg[gm][:, 1])) for gm in gms) / scale
checks.append(("max |J_injection| / max |J|", inj, "< 1e-9", inj < 1e-9))
jy = max(np.max(np.abs(pkg[gm][:, 4])) for gm in gms) / scale
checks.append(("max |J_y| / max |J_x|", jy, "< 1e-12", jy < 1e-12))
# 4. grid convergence
c = d[f"pkg_N{N_CONV}_g{gms[-1]}"][:, 0]
band = w < wmax - 0.1
dev = np.max(np.abs(c[band] / pkg[gms[-1]][band, 0] - 1))
checks.append((f"max |J(N={N_CONV}) / J(N={N_MAIN}) - 1|, gamma = {gms[-1]}", dev, "< 5e-3", dev < 5e-3))
# 5. selection rules (N = 400)
b = d["sym_base"][:, 0]; sb = np.max(np.abs(b))
for name, op, crit in (("inversion", lambda x: x[:, 0] + b, "odd under (dJ, dPi) -> -(dJ, dPi)"),
                       ("centro", lambda x: x[:, 0], "zero for dJ = dPi = 0 (centrosymmetric)"),
                       ("Pi_prop_J", lambda x: x[:, 0], "zero for Pi proportional to J"),
                       ("pol_y", lambda x: x, "zero for E along y")):
    v = np.max(np.abs(op(d[f"sym_{name}"]))) / sb
    checks.append((f"selection rule: {crit}", v, "< 1e-9", v < 1e-9))
# 6. the finite-damping curves of Fig. 3(b): Eq. (23) broadened (what the figure shows) vs Eq. (19) as printed
e23 = d["ref_eq23_lorentz_d0.1"]; e19 = d["ref_eq19_paper_d0.1"]
lo = (w > 0.2) & (w < 1.5)
dev23 = np.max(np.abs(e23[lo] / ref[lo] - 1)); dev19 = np.max(np.abs(e19[lo] / ref[lo] - 1))
checks.append(("Fig. 3(b), delta = 0.1, 0.2 < w < 1.5: |Eq.23 broadened / Eq.33 - 1| (diagnostic of the reading of "
               "their figure, not a test of the package)", dev23, "recorded", True))
checks.append(("same for Eq. 19 as printed (delta2 = 2 delta): not what the figure shows", dev19, "> 1", dev19 > 1))
pk = w[np.argmin(e23)]
checks.append(("Fig. 3(b), delta = 0.1: position of the minimum of Eq. 23 broadened (figure: ~1.9)", pk, "1.8 - 1.96",
               1.8 <= pk <= 1.96))

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
blue = {gms[0]: "#9cc3e6", gms[1]: "#4a8fcf", gms[2]: "#0b3d7a"}
for gm in gms:
    ax[0].plot(w, pkg[gm][:, 0], color=blue[gm], lw=1.6, label=fr"qkt-magnons, $\gamma={gm}$")
ax[0].plot(w, J0, color="#0b3d7a", lw=1.0, ls="--", label=r"qkt-magnons, $\gamma\to 0$")
ax[0].plot(w[w < wmax], ref[w < wmax], "k-", lw=0.9, label="Eq. (33)")
ax[0].plot(w, e23, ":", color="0.4", lw=1.2, label=r"Eq. (23), Lorentzian $\delta=0.1$ (Fig. 3b)")
ax[0].set_ylim(-0.03, 0.005); ax[0].axvline(wmax, color="0.85", lw=0.6)
ax[0].set_xlabel(r"$\omega/2SJ$"); ax[0].set_ylabel(r"$\sigma^{x,xx}_{\rm shift}(0;\omega,-\omega)$")
ax[0].legend(fontsize=6, frameon=False)
for gm in gms:
    r = d[f"ref_eq19_g{gm}"]
    ax[1].plot(w[band], pkg[gm][band, 0] / r[band] - 1, color=blue[gm], lw=1.4, label=fr"$\gamma={gm}$")
ax[1].set_xlabel(r"$\omega/2SJ$"); ax[1].set_ylabel(r"$J_{\rm pkg}/\sigma_{\rm Eq.19} - 1$")
ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "fujiwara2023.pdf")); fig.savefig(os.path.join(folder, "fujiwara2023.png"), dpi=150)
common.report(__file__, checks)
